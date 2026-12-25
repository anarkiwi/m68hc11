"""The instruction set: what each opcode does, and the opcode maps.

A handler is ``handler(cpu, o)``, ``o`` the decoded :class:`~m68hc11.cpu.Step`;
it runs with ``cpu.pc`` already past the instruction.  A map row is
``(mnemonic, mode, handler, cycles)``, and an indexed mode uses its page's register.
"""

from __future__ import annotations

from collections.abc import Callable
from operator import and_, or_, xor

CC_S, CC_X, CC_H, CC_I, CC_N, CC_Z, CC_V, CC_C = 0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01
_KEEP_NZV = 0xFF ^ (CC_N | CC_Z | CC_V)
_KEEP_NZVC = _KEEP_NZV ^ CC_C
_KEEP_ZVC = 0xFF ^ (CC_Z | CC_V | CC_C)

#: Registers one byte wide; the rest are two.
NARROW = ("a", "b", "ccr")
_NZ8 = bytes(v >> 4 & CC_N | (0 if v else CC_Z) for v in range(0x100))


def _nz16(v: int) -> int:
    return v >> 12 & CC_N | (0 if v else CC_Z)


def _nz(reg: str) -> Callable[[int], int]:
    """The N and Z bits of a value as wide as ``reg``."""
    return _NZ8.__getitem__ if reg in NARROW else _nz16


def _f_arith(bits: int, sign: int = 1):
    """``f(cpu, x, m, carry=0)``: ``x + m + carry``, or ``x - m - carry`` for a ``sign``
    of -1, in ``bits`` bits.  It sets N Z V C, and H for an 8-bit sum."""
    mask, flip = (1 << bits) - 1, 0 if sign > 0 else -1
    flags = _NZ8.__getitem__ if bits == 8 else _nz16
    half = CC_H if (bits, sign) == (8, 1) else 0
    keep = _KEEP_NZVC ^ half

    def f(cpu, x: int, m: int, carry: int = 0) -> int:
        r = x + sign * (m + carry)
        cpu.ccr = (
            cpu.ccr & keep
            | (x ^ m ^ r) << 1 & half
            | flags(r & mask)
            | ((x ^ r) & (m ^ flip ^ r)) >> (bits - 2) & CC_V
            | r >> bits & CC_C
        )
        return r & mask

    return f


_add8, _sub8, _add16, _sub16 = _f_arith(8), _f_arith(8, -1), _f_arith(16), _f_arith(16, -1)


def push(cpu, value: int, wide: bool = True) -> None:
    """Push a byte, or a word (low byte first) if ``wide``; SP is the next free byte."""
    for byte in (value & 0xFF, value >> 8 & 0xFF)[: 1 + wide]:
        cpu.write8(cpu.sp, byte)
        cpu.sp = (cpu.sp - 1) & 0xFFFF


def pull(cpu, wide: bool = True) -> int:
    """Pull a byte, or a word if ``wide``."""
    value = 0
    for _ in range(1 + wide):
        cpu.sp = (cpu.sp + 1) & 0xFFFF
        value = value << 8 | cpu.read8(cpu.sp)
    return value


def push_context(cpu) -> None:
    """Stack the registers an interrupt saves, ``cpu.CONTEXT``."""
    for reg in cpu.CONTEXT:
        push(cpu, getattr(cpu, reg), reg not in NARROW)


def _f_load(reg: str):
    read, flags = "read8" if reg in NARROW else "read16", _nz(reg)

    def h(cpu, o) -> None:
        v = getattr(cpu, read)(o.ea) if o.value is None else o.value
        setattr(cpu, reg, v)
        cpu.ccr = cpu.ccr & _KEEP_NZV | flags(v)

    return h


def _f_store(reg: str):
    write, flags = "write8" if reg in NARROW else "write16", _nz(reg)

    def h(cpu, o) -> None:
        v = getattr(cpu, reg)
        getattr(cpu, write)(o.ea, v)
        cpu.ccr = cpu.ccr & _KEEP_NZV | flags(v)

    return h


def _f_add(reg: str, carry: int = 0):
    """ADD, or ADC with ``carry`` the C bit."""

    def h(cpu, o) -> None:
        m = cpu.read8(o.ea) if o.value is None else o.value
        setattr(cpu, reg, _add8(cpu, getattr(cpu, reg), m, cpu.ccr & carry))

    return h


def _f_sub(reg: str, borrow: int = 0, store: bool = True):
    """SUB, SBC with ``borrow`` the C bit, or CMP without ``store``."""

    def h(cpu, o) -> None:
        m = cpu.read8(o.ea) if o.value is None else o.value
        r = _sub8(cpu, getattr(cpu, reg), m, cpu.ccr & borrow)
        if store:
            setattr(cpu, reg, r)

    return h


def _f_sub16(reg: str, store: bool = False):
    """CPD CPX CPY, or SUBD with ``store``."""

    def h(cpu, o) -> None:
        m = cpu.read16(o.ea) if o.value is None else o.value
        r = _sub16(cpu, getattr(cpu, reg), m)
        if store:
            setattr(cpu, reg, r)

    return h


def _f_logic(reg: str, fn: Callable[[int, int], int], store: bool = True):
    """AND ORA EOR, or BIT without ``store``."""

    def h(cpu, o) -> None:
        r = fn(getattr(cpu, reg), cpu.read8(o.ea) if o.value is None else o.value)
        if store:
            setattr(cpu, reg, r)
        cpu.ccr = cpu.ccr & _KEEP_NZV | _NZ8[r]

    return h


def _f_memory_logic(fn: Callable[[int, int], int], store: bool = True):
    """Memory combined with the mask (BSET BCLR) or the immediate (AIM OIM EIM, and
    TIM without ``store``)."""

    def h(cpu, o) -> None:
        r = fn(cpu.read8(o.ea), o.value if o.mask is None else o.mask)
        if store:
            cpu.write8(o.ea, r)
        cpu.ccr = cpu.ccr & _KEEP_NZV | _NZ8[r]

    return h


def _f_branch_bits(invert: int):
    """BRCLR: branch if every masked bit is clear; BRSET (``invert`` $FF) if set."""

    def h(cpu, o) -> None:
        if not (cpu.read8(o.ea) ^ invert) & o.mask:
            cpu.pc = o.relative

    return h


def _f_unary(fn: Callable[[int, int], tuple]):
    """``apply(cpu, v)``: set N Z V C for a one-byte operation, return its result.

    ``fn(v, c)`` is ``(result, carry, overflow)``, ``c`` the carry in; an overflow
    of None is N ^ C.
    """

    def row(v: int, c: int):
        res, carry, over = fn(v, c)
        res, carry = res & 0xFF, int(carry)
        over = res >> 7 ^ carry if over is None else int(over)
        return res, _NZ8[res] | over << 1 | carry

    table = [row(v, c) for c in (0, 1) for v in range(0x100)]

    def apply(cpu, v: int) -> int:
        res, flags = table[(cpu.ccr & CC_C) << 8 | v]
        cpu.ccr = cpu.ccr & _KEEP_NZVC | flags
        return res

    return apply


_transfer = _f_unary(lambda v, c: (v, c, 0))


def _f_modify(apply, reg: str = "", load: bool = True, store: bool = True):
    """A unary operation on ``reg``, or on memory.  TST does not ``store`` and CLR
    does not ``load``."""

    def h(cpu, o) -> None:
        v = apply(cpu, (getattr(cpu, reg) if reg else cpu.read8(o.ea)) if load else 0)
        if not store:
            return
        if reg:
            setattr(cpu, reg, v)
        else:
            cpu.write8(o.ea, v)

    return h


def _f_branch(test: Callable[[bool, bool, bool, bool], bool]):
    """A branch taken when ``test(n, z, v, c)``."""
    taken = bytes(
        test(*(bool(ccr & bit) for bit in (CC_N, CC_Z, CC_V, CC_C))) for ccr in range(0x100)
    )

    def h(cpu, o) -> None:
        if taken[cpu.ccr]:
            cpu.pc = o.relative

    return h


def _f_flag(bit: int, on: bool):
    keep, put = 0xFF ^ bit, bit if on else 0

    def h(cpu, _) -> None:
        cpu.ccr = cpu.ccr & keep | put

    return h


def _f_adjust(dst: str, src: str, by: int, zero: bool = False):
    """``dst = src + by`` for the index registers and SP; Z follows if ``zero``."""

    def h(cpu, _) -> None:
        v = (getattr(cpu, src) + by) & 0xFFFF
        setattr(cpu, dst, v)
        if zero:
            cpu.ccr = cpu.ccr & ~CC_Z | (0 if v else CC_Z)

    return h


def _f_add_b(reg: str):
    def h(cpu, _) -> None:
        setattr(cpu, reg, (getattr(cpu, reg) + cpu.b) & 0xFFFF)

    return h


def _f_exchange(reg: str):
    def h(cpu, _) -> None:
        d = cpu.d
        cpu.d = getattr(cpu, reg)
        setattr(cpu, reg, d)

    return h


def _f_push(reg: str):
    def h(cpu, _) -> None:
        push(cpu, getattr(cpu, reg), reg not in NARROW)

    return h


def _f_pull(reg: str):
    def h(cpu, _) -> None:
        setattr(cpu, reg, pull(cpu, reg not in NARROW))

    return h


def _f_shift_d(left: bool):
    """ASLD, or LSRD."""

    def h(cpu, _) -> None:
        d = cpu.d
        res, carry = ((d << 1) & 0xFFFF, d >> 15) if left else (d >> 1, d & 1)
        cpu.d = res
        flags = _nz16(res)
        cpu.ccr = cpu.ccr & _KEEP_NZVC | flags | (flags >> 3 ^ carry) << 1 | carry

    return h


def _f_divide(shift: int):
    """IDIV is D / X; FDIV (``shift`` 16) is the fraction D / X, which overflows
    unless D < X.  The quotient goes to X and the remainder to D."""

    def h(cpu, _) -> None:
        num, den = cpu.d, cpu.x
        if den == 0 or num >> (16 - shift) >= den:
            cpu.x = 0xFFFF
            flags = (CC_V if shift else 0) | (0 if den else CC_C)
        else:
            cpu.x, cpu.d = divmod(num << shift, den)
            flags = 0 if cpu.x else CC_Z
        cpu.ccr = cpu.ccr & _KEEP_ZVC | flags

    return h


def _op_nop(_cpu, _) -> None:
    pass


def _op_addd(cpu, o) -> None:
    cpu.d = _add16(cpu, cpu.d, cpu.read16(o.ea) if o.value is None else o.value)


def _op_aba(cpu, _) -> None:
    cpu.a = _add8(cpu, cpu.a, cpu.b)


def _op_sba(cpu, _) -> None:
    cpu.a = _sub8(cpu, cpu.a, cpu.b)


def _op_cba(cpu, _) -> None:
    _sub8(cpu, cpu.a, cpu.b)


def _op_tab(cpu, _) -> None:
    cpu.b = _transfer(cpu, cpu.a)


def _op_tba(cpu, _) -> None:
    cpu.a = _transfer(cpu, cpu.b)


def _op_mul(cpu, _) -> None:
    r = cpu.a * cpu.b
    cpu.d = r
    cpu.ccr = cpu.ccr & ~CC_C | r >> 7 & CC_C


def _op_daa(cpu, _) -> None:
    """V is undefined after DAA, and is left as it was."""
    a = cpu.a
    lo, hi = a & 0x0F, a >> 4
    low = cpu.ccr & CC_H or lo > 9
    carry = cpu.ccr & CC_C or hi > 9 or (hi == 9 and lo > 9)
    res = (a + (0x06 if low else 0) + (0x60 if carry else 0)) & 0xFF
    cpu.a = res
    cpu.ccr = cpu.ccr & (_KEEP_NZVC | CC_V) | _NZ8[res] | (CC_C if carry else 0)


def _op_tap(cpu, _) -> None:
    """Software can clear the X mask but never set it."""
    cpu.ccr = cpu.a & (cpu.ccr | ~CC_X)


def _op_tpa(cpu, _) -> None:
    cpu.a = cpu.ccr


def _op_stop(cpu, _) -> None:
    """A no-operation while the S bit disables it."""
    if not cpu.ccr & CC_S:
        cpu.stopped = True


def _op_wai(cpu, _) -> None:
    push_context(cpu)
    cpu.waiting = cpu.stacked = True


def _op_slp(cpu, _) -> None:
    """The HD6303 sleeps without stacking; it stacks when the interrupt is taken."""
    cpu.waiting = True


def _op_swi(cpu, _) -> None:
    push_context(cpu)
    cpu.ccr |= CC_I
    cpu.pc = cpu.read16(cpu.SWI_VECTOR)


def _op_rti(cpu, _) -> None:
    for reg in reversed(cpu.CONTEXT):
        setattr(cpu, reg, pull(cpu, reg not in NARROW))


def _op_jmp(cpu, o) -> None:
    cpu.pc = o.ea


def _op_jsr(cpu, o) -> None:
    push(cpu, cpu.pc)
    cpu.pc = o.ea


_op_rts = _f_pull("pc")
_op_xgdx = _f_exchange("x")
_op_aim = _f_memory_logic(and_)
_op_oim = _f_memory_logic(or_)
_op_eim = _f_memory_logic(xor)
_op_tim = _f_memory_logic(and_, store=False)
_op_bset = _f_memory_logic(or_)
_op_bclr = _f_memory_logic(lambda m, mask: m & ~mask)
_op_brset = _f_branch_bits(0xFF)
_op_brclr = _f_branch_bits(0x00)
_op_subd = _f_sub16("d", store=True)
_cpd, _cpx, _cpy = _f_sub16("d"), _f_sub16("x"), _f_sub16("y")
_ldd, _ldx, _ldy, _lds = _f_load("d"), _f_load("x"), _f_load("y"), _f_load("sp")
_std, _stx, _sty, _sts = _f_store("d"), _f_store("x"), _f_store("y"), _f_store("sp")

Entry = tuple[str, str, Callable, int]

#: $20-$2F in order: taken when ``test(n, z, v, c)``.
_BRANCHES = {
    "BRA": lambda n, z, v, c: True,
    "BRN": lambda n, z, v, c: False,
    "BHI": lambda n, z, v, c: not (c or z),
    "BLS": lambda n, z, v, c: c or z,
    "BCC": lambda n, z, v, c: not c,
    "BCS": lambda n, z, v, c: c,
    "BNE": lambda n, z, v, c: not z,
    "BEQ": lambda n, z, v, c: z,
    "BVC": lambda n, z, v, c: not v,
    "BVS": lambda n, z, v, c: v,
    "BPL": lambda n, z, v, c: not n,
    "BMI": lambda n, z, v, c: n,
    "BGE": lambda n, z, v, c: n == v,
    "BLT": lambda n, z, v, c: n != v,
    "BGT": lambda n, z, v, c: not z and n == v,
    "BLE": lambda n, z, v, c: z or n != v,
}

#: The low nibble of $40-$7F: ``(result, carry, overflow)`` of ``(v, c)`` for :func:`_f_unary`.
_UNARY = {
    0x0: ("NEG", lambda v, c: (-v, v != 0, v == 0x80)),
    0x3: ("COM", lambda v, c: (~v, 1, 0)),
    0x4: ("LSR", lambda v, c: (v >> 1, v & 1, None)),
    0x6: ("ROR", lambda v, c: (v >> 1 | c << 7, v & 1, None)),
    0x7: ("ASR", lambda v, c: (v >> 1 | v & 0x80, v & 1, None)),
    0x8: ("ASL", lambda v, c: (v << 1, v >> 7, None)),
    0x9: ("ROL", lambda v, c: (v << 1 | c, v >> 7, None)),
    0xA: ("DEC", lambda v, c: (v - 1, c, v == 0x80)),
    0xC: ("INC", lambda v, c: (v + 1, c, v == 0x7F)),
    0xD: ("TST", lambda v, c: (v, 0, 0)),
    0xF: ("CLR", lambda v, c: (0, 0, 0)),
}

#: The low nibble of $80-$BF (A) and $C0-$FF (B): the handler for a register.
_ACCUMULATOR = {
    0x0: ("SUB", _f_sub),
    0x1: ("CMP", lambda reg: _f_sub(reg, store=False)),
    0x2: ("SBC", lambda reg: _f_sub(reg, CC_C)),
    0x4: ("AND", lambda reg: _f_logic(reg, and_)),
    0x5: ("BIT", lambda reg: _f_logic(reg, and_, store=False)),
    0x6: ("LDA", _f_load),
    0x7: ("STA", _f_store),
    0x8: ("EOR", lambda reg: _f_logic(reg, xor)),
    0x9: ("ADC", lambda reg: _f_add(reg, CC_C)),
    0xA: ("ORA", lambda reg: _f_logic(reg, or_)),
    0xB: ("ADD", _f_add),
}


def _unary_rows(memory_cycles: int, accumulators: bool = True):
    """``NEGA`` at $40, ``NEGB`` at $50, ``NEG`` indexed at $60 and extended at
    $70, and so on; a prefix page has the indexed column alone."""
    for low, (name, fn) in _UNARY.items():
        apply, how = _f_unary(fn), {"load": name != "CLR", "store": name != "TST"}
        memory = _f_modify(apply, **how)
        yield 0x60 + low, (name, "idx", memory, memory_cycles)
        if accumulators:
            yield 0x40 + low, (name + "A", "inh", _f_modify(apply, "a", **how), 2)
            yield 0x50 + low, (name + "B", "inh", _f_modify(apply, "b", **how), 2)
            yield 0x70 + low, (name, "ext", memory, memory_cycles)


def _accumulator_rows(columns: dict[int, tuple[str, int]]):
    """The 8-bit operations on A and B in ``columns``,
    ``{high nibble: (mode, cycles)}``.  Nothing stores to an immediate."""
    for base, reg in ((0x80, "a"), (0xC0, "b")):
        for low, (stem, factory) in _ACCUMULATOR.items():
            handler = factory(reg)
            for high, (mode, cycles) in columns.items():
                if (stem, mode) != ("STA", "imm8"):
                    yield base + high + low, (stem + reg.upper(), mode, handler, cycles)


_COLUMNS = {0x00: ("imm8", 2), 0x10: ("dir", 3), 0x20: ("idx", 4), 0x30: ("ext", 4)}

PAGE1: dict[int, Entry] = {
    0x00: ("TEST", "inh", _op_nop, 1),
    0x01: ("NOP", "inh", _op_nop, 2),
    0x02: ("IDIV", "inh", _f_divide(0), 41),
    0x03: ("FDIV", "inh", _f_divide(16), 41),
    0x04: ("LSRD", "inh", _f_shift_d(False), 3),
    0x05: ("ASLD", "inh", _f_shift_d(True), 3),
    0x06: ("TAP", "inh", _op_tap, 2),
    0x07: ("TPA", "inh", _op_tpa, 2),
    0x08: ("INX", "inh", _f_adjust("x", "x", 1, zero=True), 3),
    0x09: ("DEX", "inh", _f_adjust("x", "x", -1, zero=True), 3),
    0x0A: ("CLV", "inh", _f_flag(CC_V, False), 2),
    0x0B: ("SEV", "inh", _f_flag(CC_V, True), 2),
    0x0C: ("CLC", "inh", _f_flag(CC_C, False), 2),
    0x0D: ("SEC", "inh", _f_flag(CC_C, True), 2),
    0x0E: ("CLI", "inh", _f_flag(CC_I, False), 2),
    0x0F: ("SEI", "inh", _f_flag(CC_I, True), 2),
    0x10: ("SBA", "inh", _op_sba, 2),
    0x11: ("CBA", "inh", _op_cba, 2),
    0x12: ("BRSET", "brdir", _op_brset, 6),
    0x13: ("BRCLR", "brdir", _op_brclr, 6),
    0x14: ("BSET", "bdir", _op_bset, 6),
    0x15: ("BCLR", "bdir", _op_bclr, 6),
    0x16: ("TAB", "inh", _op_tab, 2),
    0x17: ("TBA", "inh", _op_tba, 2),
    0x19: ("DAA", "inh", _op_daa, 2),
    0x1B: ("ABA", "inh", _op_aba, 2),
    0x1C: ("BSET", "bidx", _op_bset, 7),
    0x1D: ("BCLR", "bidx", _op_bclr, 7),
    0x1E: ("BRSET", "bridx", _op_brset, 7),
    0x1F: ("BRCLR", "bridx", _op_brclr, 7),
    **{
        0x20 + i: (name, "rel", _f_branch(test), 3)
        for i, (name, test) in enumerate(_BRANCHES.items())
    },
    0x30: ("TSX", "inh", _f_adjust("x", "sp", 1), 3),
    0x31: ("INS", "inh", _f_adjust("sp", "sp", 1), 3),
    0x32: ("PULA", "inh", _f_pull("a"), 4),
    0x33: ("PULB", "inh", _f_pull("b"), 4),
    0x34: ("DES", "inh", _f_adjust("sp", "sp", -1), 3),
    0x35: ("TXS", "inh", _f_adjust("sp", "x", -1), 3),
    0x36: ("PSHA", "inh", _f_push("a"), 3),
    0x37: ("PSHB", "inh", _f_push("b"), 3),
    0x38: ("PULX", "inh", _f_pull("x"), 5),
    0x39: ("RTS", "inh", _op_rts, 5),
    0x3A: ("ABX", "inh", _f_add_b("x"), 3),
    0x3B: ("RTI", "inh", _op_rti, 12),
    0x3C: ("PSHX", "inh", _f_push("x"), 4),
    0x3D: ("MUL", "inh", _op_mul, 10),
    0x3E: ("WAI", "inh", _op_wai, 14),
    0x3F: ("SWI", "inh", _op_swi, 14),
    **dict(_unary_rows(6)),
    0x6E: ("JMP", "idx", _op_jmp, 3),
    0x7E: ("JMP", "ext", _op_jmp, 3),
    **dict(_accumulator_rows(_COLUMNS)),
    0x83: ("SUBD", "imm16", _op_subd, 4),
    0x8C: ("CPX", "imm16", _cpx, 4),
    0x8D: ("BSR", "rel", _op_jsr, 6),
    0x8E: ("LDS", "imm16", _lds, 3),
    0x8F: ("XGDX", "inh", _op_xgdx, 3),
    0x93: ("SUBD", "dir", _op_subd, 5),
    0x9C: ("CPX", "dir", _cpx, 5),
    0x9D: ("JSR", "dir", _op_jsr, 5),
    0x9E: ("LDS", "dir", _lds, 4),
    0x9F: ("STS", "dir", _sts, 4),
    0xA3: ("SUBD", "idx", _op_subd, 6),
    0xAC: ("CPX", "idx", _cpx, 6),
    0xAD: ("JSR", "idx", _op_jsr, 6),
    0xAE: ("LDS", "idx", _lds, 5),
    0xAF: ("STS", "idx", _sts, 5),
    0xB3: ("SUBD", "ext", _op_subd, 6),
    0xBC: ("CPX", "ext", _cpx, 6),
    0xBD: ("JSR", "ext", _op_jsr, 6),
    0xBE: ("LDS", "ext", _lds, 5),
    0xBF: ("STS", "ext", _sts, 5),
    0xC3: ("ADDD", "imm16", _op_addd, 4),
    0xCC: ("LDD", "imm16", _ldd, 3),
    0xCE: ("LDX", "imm16", _ldx, 3),
    0xCF: ("STOP", "inh", _op_stop, 2),
    0xD3: ("ADDD", "dir", _op_addd, 5),
    0xDC: ("LDD", "dir", _ldd, 4),
    0xDD: ("STD", "dir", _std, 4),
    0xDE: ("LDX", "dir", _ldx, 4),
    0xDF: ("STX", "dir", _stx, 4),
    0xE3: ("ADDD", "idx", _op_addd, 6),
    0xEC: ("LDD", "idx", _ldd, 5),
    0xED: ("STD", "idx", _std, 5),
    0xEE: ("LDX", "idx", _ldx, 5),
    0xEF: ("STX", "idx", _stx, 5),
    0xF3: ("ADDD", "ext", _op_addd, 6),
    0xFC: ("LDD", "ext", _ldd, 5),
    0xFD: ("STD", "ext", _std, 5),
    0xFE: ("LDX", "ext", _ldx, 5),
    0xFF: ("STX", "ext", _stx, 5),
}

#: Page 2 ($18): the Y register, and indexing by Y.
PAGE2: dict[int, Entry] = {
    0x08: ("INY", "inh", _f_adjust("y", "y", 1, zero=True), 4),
    0x09: ("DEY", "inh", _f_adjust("y", "y", -1, zero=True), 4),
    0x1C: ("BSET", "bidx", _op_bset, 8),
    0x1D: ("BCLR", "bidx", _op_bclr, 8),
    0x1E: ("BRSET", "bridx", _op_brset, 8),
    0x1F: ("BRCLR", "bridx", _op_brclr, 8),
    0x30: ("TSY", "inh", _f_adjust("y", "sp", 1), 4),
    0x35: ("TYS", "inh", _f_adjust("sp", "y", -1), 4),
    0x38: ("PULY", "inh", _f_pull("y"), 6),
    0x3A: ("ABY", "inh", _f_add_b("y"), 4),
    0x3C: ("PSHY", "inh", _f_push("y"), 5),
    **dict(_unary_rows(7, accumulators=False)),
    0x6E: ("JMP", "idx", _op_jmp, 4),
    **dict(_accumulator_rows({0x20: ("idx", 5)})),
    0x8C: ("CPY", "imm16", _cpy, 5),
    0x8F: ("XGDY", "inh", _f_exchange("y"), 4),
    0x9C: ("CPY", "dir", _cpy, 6),
    0xA3: ("SUBD", "idx", _op_subd, 7),
    0xAC: ("CPY", "idx", _cpy, 7),
    0xAD: ("JSR", "idx", _op_jsr, 7),
    0xAE: ("LDS", "idx", _lds, 6),
    0xAF: ("STS", "idx", _sts, 6),
    0xBC: ("CPY", "ext", _cpy, 7),
    0xCE: ("LDY", "imm16", _ldy, 4),
    0xDE: ("LDY", "dir", _ldy, 5),
    0xDF: ("STY", "dir", _sty, 5),
    0xE3: ("ADDD", "idx", _op_addd, 7),
    0xEC: ("LDD", "idx", _ldd, 6),
    0xED: ("STD", "idx", _std, 6),
    0xEE: ("LDY", "idx", _ldy, 6),
    0xEF: ("STY", "idx", _sty, 6),
    0xFE: ("LDY", "ext", _ldy, 5),
    0xFF: ("STY", "ext", _sty, 5),
}

#: Page 3 ($1A): CPD, and CPY LDY STY indexed by X.
PAGE3: dict[int, Entry] = {
    0x83: ("CPD", "imm16", _cpd, 5),
    0x93: ("CPD", "dir", _cpd, 6),
    0xA3: ("CPD", "idx", _cpd, 7),
    0xAC: ("CPY", "idx", _cpy, 7),
    0xB3: ("CPD", "ext", _cpd, 7),
    0xEE: ("LDY", "idx", _ldy, 6),
    0xEF: ("STY", "idx", _sty, 6),
}

#: Page 4 ($CD): CPD CPX LDX STX indexed by Y.
PAGE4: dict[int, Entry] = {
    0xA3: ("CPD", "idx", _cpd, 7),
    0xAC: ("CPX", "idx", _cpx, 7),
    0xEE: ("LDX", "idx", _ldx, 6),
    0xEF: ("STX", "idx", _stx, 6),
}

#: Not on the HD6301/HD6303: TEST, IDIV, FDIV, the bit operations, XGDX at $8F and STOP.
_HC11_ONLY = (0x00, 0x02, 0x03, 0x12, 0x13, 0x14, 0x15, 0x1C, 0x1D, 0x1E, 0x1F, 0x8F, 0xCF)

#: The HD6301/HD6303's one page, where $18 and $1A are opcodes and not prefixes.
PAGE1_6303: dict[int, Entry] = {
    **{code: row for code, row in PAGE1.items() if code not in _HC11_ONLY},
    0x18: ("XGDX", "inh", _op_xgdx, 2),
    0x1A: ("SLP", "inh", _op_slp, 4),
    0x61: ("AIM", "immidx", _op_aim, 7),
    0x62: ("OIM", "immidx", _op_oim, 7),
    0x65: ("EIM", "immidx", _op_eim, 7),
    0x6B: ("TIM", "immidx", _op_tim, 5),
    0x71: ("AIM", "immdir", _op_aim, 6),
    0x72: ("OIM", "immdir", _op_oim, 6),
    0x75: ("EIM", "immdir", _op_eim, 6),
    0x7B: ("TIM", "immdir", _op_tim, 4),
}
