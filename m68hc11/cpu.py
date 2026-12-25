"""The machine: registers, a flat memory, decode, the run loop and the timer.

Big-endian.  The stack grows down and ``SP`` is the next free byte.  An undefined
opcode raises :class:`IllegalOpcode`; nothing is ever decoded as something else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import NamedTuple

from . import ops
from .ops import CC_C, CC_H, CC_I, CC_N, CC_S, CC_V, CC_X, CC_Z


class HC11Error(Exception):
    """Base class for emulator errors."""


class IllegalOpcode(HC11Error):
    """Raised when an undefined opcode is executed."""


def _branch(end: int, offset: int) -> int:
    return (end + (offset ^ 0x80) - 0x80) & 0xFFFF


class Mode(NamedTuple):
    """An addressing mode: its operand bytes, how they are written (``i`` the index
    register, ``t`` the branch target), and ``operands(raw, at, end)`` giving
    ``(ea, value, relative, mask)``, an indexed ``ea`` being its offset alone."""

    size: int
    syntax: str
    operands: Callable


def _relative(r, k, e) -> tuple:
    target = _branch(e, r[k])
    return target, None, target, None


MODES = {
    "inh": Mode(0, "", lambda r, k, e: (None, None, None, None)),
    "imm8": Mode(1, "#${0:02X}", lambda r, k, e: (None, r[k], None, None)),
    "imm16": Mode(2, "#${0:02X}{1:02X}", lambda r, k, e: (None, r[k] << 8 | r[k + 1], None, None)),
    "dir": Mode(1, "${0:02X}", lambda r, k, e: (r[k], None, None, None)),
    "ext": Mode(2, "${0:02X}{1:02X}", lambda r, k, e: (r[k] << 8 | r[k + 1], None, None, None)),
    "idx": Mode(1, "${0:02X},{i}", lambda r, k, e: (r[k], None, None, None)),
    "rel": Mode(1, "${t:04X}", _relative),
    "bdir": Mode(2, "${0:02X},#${1:02X}", lambda r, k, e: (r[k], None, None, r[k + 1])),
    "bidx": Mode(2, "${0:02X},{i},#${1:02X}", lambda r, k, e: (r[k], None, None, r[k + 1])),
    "brdir": Mode(
        3,
        "${0:02X},#${1:02X},${t:04X}",
        lambda r, k, e: (r[k], None, _branch(e, r[k + 2]), r[k + 1]),
    ),
    "bridx": Mode(
        3,
        "${0:02X},{i},#${1:02X},${t:04X}",
        lambda r, k, e: (r[k], None, _branch(e, r[k + 2]), r[k + 1]),
    ),
    "immdir": Mode(2, "#${0:02X},${1:02X}", lambda r, k, e: (r[k + 1], r[k], None, None)),
    "immidx": Mode(2, "#${0:02X},${1:02X},{i}", lambda r, k, e: (r[k + 1], r[k], None, None)),
}

#: How control leaves the operations that do not just run on.
_FLOW = {
    "BRA": "jump",
    "JMP": "jump",
    "BSR": "call",
    "JSR": "call",
    "RTS": "return",
    "RTI": "return",
}
#: Modes whose memory operand has an address of its own.
_DIRECT_MODES = ("dir", "ext", "bdir", "brdir", "immdir")


class Step(NamedTuple):
    """One decoded instruction: returned by :meth:`HC11.step` and
    :meth:`HC11.disassemble`, and passed to the trace callback.

    ``kind`` is ``seq`` (on to :attr:`end`), ``branch`` (to :attr:`end` or
    :attr:`target`), ``jump`` (to :attr:`target`), ``call`` (to :attr:`target`,
    returning to :attr:`end`), ``return``, or ``illegal``.
    """

    pc: int
    opcode: bytes  # every byte, a prefix included
    cycles: int = 0
    op: str = ""  # the operation, e.g. "JSR"; "" if illegal
    mode: str = ""  # a key of MODES; "" if illegal
    kind: str = "illegal"  # how control leaves it
    index: str = "X"  # the register an indexed mode uses
    value: int | None = None  # the immediate
    mask: int | None = None  # of a bit operation
    relative: int | None = None  # the target of a relative branch
    ea: int | None = None  # the effective address

    @property
    def mnemonic(self) -> str:
        """The instruction as text, ``???`` if illegal."""
        if not self.op:
            return "???"
        mode = MODES[self.mode]
        operands = self.opcode[len(self.opcode) - mode.size :]
        return f"{self.op} {mode.syntax.format(*operands, i=self.index, t=self.relative)}".rstrip()

    @property
    def end(self) -> int:
        """The address after the instruction."""
        return self.pc + len(self.opcode)

    @property
    def target(self) -> int | None:
        """Where a transfer goes; ``None`` if indexed, or not a transfer."""
        if self.relative is None and self.kind in ("jump", "call") and self.mode != "idx":
            return self.ea
        return self.relative

    @property
    def ref(self) -> int | None:
        """The address of the memory operand; ``None`` if indexed, or without one."""
        if self.mode in _DIRECT_MODES and self.kind not in ("jump", "call"):
            return self.ea
        return None


@dataclass
class State:
    """Snapshot returned by :meth:`HC11.call`."""

    a: int
    b: int
    d: int
    x: int
    y: int
    sp: int
    pc: int
    ccr: int
    s: bool
    x_irq: bool
    h: bool
    i: bool
    n: bool
    z: bool
    v: bool
    c: bool
    cycles: int  # bus cycles elapsed during the call


_STATE = [f.name for f in fields(State)][:-1]
_INDEX = Step._fields.index("index")


class _Row(NamedTuple):
    """An opcode ready to decode: ``skip`` bytes of opcode in ``size`` of instruction."""

    op: str
    mode: str
    handler: Callable
    cycles: int
    kind: str
    skip: int
    size: int
    index: str
    operands: Callable
    indexed: bool


def _compile(table: dict, index: str = "X", skip: int = 1, prefixes: dict | None = None) -> list:
    """A 256-entry decode table: None where undefined, a table for a prefix byte,
    else a :class:`_Row`."""
    rows: list = [None] * 0x100
    for code, (op, mode, handler, cycles) in table.items():
        size, syntax, operands = MODES[mode]
        kind = _FLOW.get(op) or ("branch" if "{t" in syntax else "seq")
        rows[code] = _Row(
            op, mode, handler, cycles, kind, skip, skip + size, index, operands, "{i}" in syntax
        )
    for code, (register, page) in (prefixes or {}).items():
        rows[code] = _compile(page, register, 2)
    return rows


def _hooked(hooks: dict, start: int, end: int, fn: Callable) -> dict:
    """``hooks`` with ``fn`` on each address of ``[start, end]`` that has none."""
    return dict.fromkeys(range(start & 0xFFFF, (end & 0xFFFF) + 1), fn) | hooks


def _flag(mask: int) -> property:
    def get(self) -> bool:
        return bool(self.ccr & mask)

    def put(self, on) -> None:
        self.ccr = self.ccr | mask if on else self.ccr & ~mask

    return property(get, put)


_TCNT = 0x0E
_TOC = {0x14 + 2 * n: n for n in range(1, 6)}
_TFLG1, _TFLG2 = 0x23, 0x25
_REG8 = {
    0x20: "tctl1",
    0x21: "tctl2",
    0x22: "tmsk1",
    _TFLG1: "tflg1",
    0x24: "tmsk2",
    _TFLG2: "tflg2",
    0x26: "pactl",
}
#: Output compare ``n``: its bit in TFLG1 and TMSK1, in priority order, and its vector.
_OCF = {1: 0x80, 2: 0x40, 3: 0x20, 4: 0x10, 5: 0x08}
_OC_BITS = sum(_OCF.values())
_OC_VECTOR = {1: 0xFFE8, 2: 0xFFE6, 3: 0xFFE4, 4: 0xFFE2, 5: 0xFFE0}
_TOF, _TOF_VECTOR = 0x80, 0xFFDE
_PRESCALE = (1, 4, 8, 16)


class HC11:
    """A Motorola 68HC11 CPU core with a flat memory, ``$0000-$FFFF``."""

    #: The interrupt vector table: ``{address: source}``.
    VECTORS = {
        0xFFD6: "SCI",
        0xFFD8: "SPI",
        0xFFDA: "PAI",
        0xFFDC: "PAOV",
        0xFFDE: "TOF",
        0xFFE0: "OC5",
        0xFFE2: "OC4",
        0xFFE4: "OC3",
        0xFFE6: "OC2",
        0xFFE8: "OC1",
        0xFFEA: "IC3",
        0xFFEC: "IC2",
        0xFFEE: "IC1",
        0xFFF0: "RTI",
        0xFFF2: "IRQ",
        0xFFF4: "XIRQ",
        0xFFF6: "SWI",
        0xFFF8: "ILLOP",
        0xFFFA: "COP",
        0xFFFC: "CLM",
        0xFFFE: "RESET",
    }
    SWI_VECTOR = 0xFFF6
    #: The registers an interrupt stacks, first pushed first.
    CONTEXT = ("pc", "y", "x", "a", "b", "ccr")
    DECODE = _compile(
        ops.PAGE1, prefixes={0x18: ("Y", ops.PAGE2), 0x1A: ("X", ops.PAGE3), 0xCD: ("Y", ops.PAGE4)}
    )

    def __init__(self, *, ram_fill: int = 0x00) -> None:
        self.mem = bytearray([ram_fill & 0xFF]) * 0x10000
        self.a = self.b = self.x = self.y = self.pc = 0
        self.sp = 0x01FF
        self.ccr = CC_S | CC_X | CC_I
        self.cycles = 0
        self.stopped = False
        self.waiting = False
        self.stacked = False  # WAI has stacked the context its interrupt will need
        self._read_hooks: dict[int, Callable[[int], int]] = {}
        self._write_hooks: dict[int, Callable[[int, int], None]] = {}
        self._trace: Callable[[Step], None] | None = None
        self._decoded: dict[int, tuple] = {}  # what step() decoded, by address
        self._timer_on = False
        self.io_base = 0x1000
        self.tcnt = 0
        self.toc = dict.fromkeys(_OCF, 0)
        self.tmsk1 = self.tflg1 = self.tmsk2 = self.tflg2 = 0
        self.tctl1 = self.tctl2 = self.pactl = 0
        self._prescaled = 0  # bus cycles not yet a timer tick
        self.irq_counts: dict[int, int] = {}

    s = _flag(CC_S)
    x_irq = _flag(CC_X)
    h = _flag(CC_H)
    i = _flag(CC_I)
    n = _flag(CC_N)
    z = _flag(CC_Z)
    v = _flag(CC_V)
    c = _flag(CC_C)

    @property
    def d(self) -> int:
        """A and B as one 16-bit register, A the high byte."""
        return self.a << 8 | self.b

    @d.setter
    def d(self, value: int) -> None:
        self.a, self.b = value >> 8 & 0xFF, value & 0xFF

    def load(self, data: bytes, base: int) -> None:
        """Copy ``data`` to ``base``, past the I/O hooks; it wraps at ``$FFFF``."""
        if len(data) > 0x10000:
            raise ValueError(f"{len(data)} bytes do not fit a 64 KB address space")
        base &= 0xFFFF
        head = bytes(data[: 0x10000 - base])
        self.mem[base : base + len(head)] = head
        self.mem[: len(data) - len(head)] = data[len(head) :]

    def read8(self, addr: int) -> int:
        """The byte at ``addr``, from its read hook if it has one."""
        addr &= 0xFFFF
        if self._read_hooks:
            hook = self._read_hooks.get(addr)
            if hook:
                return hook(addr) & 0xFF
        return self.mem[addr]

    def write8(self, addr: int, val: int) -> None:
        """Store a byte at ``addr``, or give it to its write hook."""
        addr &= 0xFFFF
        if self._write_hooks:
            hook = self._write_hooks.get(addr)
            if hook:
                hook(addr, val & 0xFF)
                return
        self.mem[addr] = val & 0xFF

    def read16(self, addr: int) -> int:
        """The big-endian word at ``addr``."""
        return self.read8(addr) << 8 | self.read8(addr + 1)

    def write16(self, addr: int, value: int) -> None:
        """Store a big-endian word at ``addr``."""
        self.write8(addr, value >> 8)
        self.write8(addr + 1, value)

    def read(self, addr: int, n: int = 1) -> bytes:
        """``n`` bytes from ``addr``."""
        return bytes(self.read8(addr + i) for i in range(n))

    def write(self, addr: int, data: bytes | int) -> None:
        """Store a byte, or bytes, at ``addr``."""
        for i, byte in enumerate([data] if isinstance(data, int) else data):
            self.write8(addr + i, byte)

    def on_read(self, start: int, end: int, fn: Callable[[int], int]) -> None:
        """Read ``[start, end]`` (inclusive) through ``fn(addr)``; the first hook
        registered for an address keeps it."""
        self._read_hooks = _hooked(self._read_hooks, start, end, fn)
        self._decoded.clear()

    def on_write(self, start: int, end: int, fn: Callable[[int, int], None]) -> None:
        """As :meth:`on_read`, for writes through ``fn(addr, value)``."""
        self._write_hooks = _hooked(self._write_hooks, start, end, fn)

    def set_regs(
        self, *, a=None, b=None, d=None, x=None, y=None, sp=None, pc=None, ccr=None
    ) -> None:
        """Set the registers given; ``a`` and ``b`` override ``d``."""
        given = {"d": d, "a": a, "b": b, "x": x, "y": y, "sp": sp, "pc": pc, "ccr": ccr}
        for reg, value in given.items():
            if value is not None:
                setattr(self, reg, value & (0xFF if reg in ops.NARROW else 0xFFFF))

    def reset_cycles(self) -> None:
        """Zero the running cycle count."""
        self.cycles = 0

    def _fetch(self, pc: int) -> list:
        """The bytes of the instruction at ``pc``, each read once through the hooks."""
        raw = [self.read8(pc)]
        row = self.DECODE[raw[0]]
        if isinstance(row, list):
            raw.append(self.read8(pc + 1))
            row = row[raw[1]]
        if row:
            raw += [self.read8(pc + i) for i in range(len(raw), row.size)]
        return raw

    def _decode(self, pc: int, keep: bool = False) -> tuple:
        """``(opcode, Step, handler, offset, head, end)`` for the instruction at ``pc``.

        An undefined opcode has no handler.  An indexed mode has an ``offset``, and
        its ``Step`` is yet to be made, by :meth:`_indexed`.  With ``keep`` the
        result is remembered, for as long as memory holds ``opcode`` at ``pc``.
        """
        hooks = self._read_hooks
        plain = pc <= 0xFFFB and not (hooks and any(pc + i in hooks for i in range(5)))
        raw = self.mem[pc : pc + 5] if plain else self._fetch(pc)
        row, size = self.DECODE[raw[0]], 1
        if isinstance(row, list):
            row, size = row[raw[1]], 2
        if row is None:
            opcode = bytes(raw[:size])
            hit = opcode, Step(pc, opcode), None, None, None, pc
        else:
            op, mode, handler, cycles, kind, skip, size, index, operands, indexed = row
            opcode, end = bytes(raw[:size]), (pc + size) & 0xFFFF
            ea, value, relative, mask = operands(raw, skip, end)
            st = Step(pc, opcode, cycles, op, mode, kind, index, value, mask, relative, ea)
            hit = opcode, st, handler, ea if indexed else None, st[:-1], end
        if keep and plain:
            self._decoded[pc] = hit
        return hit

    def _indexed(self, offset: int, head: tuple) -> Step:
        """The ``Step`` of an indexed instruction, as the index register stands."""
        index = self.y if head[_INDEX] == "Y" else self.x
        return Step._make(head + ((index + offset) & 0xFFFF,))

    def step(self) -> Step:
        """Decode and execute a single instruction, returning a :class:`Step`."""
        pc = self.pc
        hit = self._decoded.get(pc)
        if hit is None or not self.mem.startswith(hit[0], pc):
            hit = self._decode(pc, keep=True)
        opcode, st, handler, offset, head, self.pc = hit
        if handler is None:
            raise IllegalOpcode(f"illegal opcode ${opcode.hex().upper()} at ${pc:04X}")
        if offset is not None:
            st = self._indexed(offset, head)
        if self._trace is not None:
            self._trace(st)
        handler(self, st)
        self.cycles += st[2]
        return st

    def disassemble(self, addr: int) -> Step:
        """Decode the instruction at ``addr`` without executing it."""
        _, st, _, offset, head, _ = self._decode(addr & 0xFFFF)
        return st if offset is None else self._indexed(offset, head)

    def set_trace(self, fn: Callable[[Step], None] | None) -> None:
        """Install (or clear with ``None``) a callback run before each instruction."""
        self._trace = fn

    def run(
        self,
        *,
        max_steps: int | None = None,
        until_pc: int | None = None,
        until_cycles: int | None = None,
    ) -> str:
        """Execute until a stop condition is hit; return the stop reason.

        Reasons: ``"max_steps"``, ``"until_pc"``, ``"until_cycles"``,
        ``"wai"``, ``"stop"``, ``"illegal"``.
        """
        self.stopped = self.waiting = self.stacked = False
        steps = 0
        while True:
            if until_pc is not None and self.pc == until_pc:
                return "until_pc"
            if until_cycles is not None and self.cycles >= until_cycles:
                return "until_cycles"
            if max_steps is not None and steps >= max_steps:
                return "max_steps"
            try:
                st = self.step()
            except IllegalOpcode:
                return "illegal"
            steps += 1
            if self._timer_on:
                self._tick(st.cycles)
            if self.stopped:
                return "stop"
            if self.waiting and not (self._timer_on and self._sleep(until_cycles)):
                return "wai"

    def call(
        self,
        addr: int,
        *,
        a=None,
        b=None,
        d=None,
        x=None,
        y=None,
        max_steps: int = 1_000_000,
        sentinel: int = 0xFFFE,  # pylint: disable=redefined-builtin
    ) -> State:
        """Call ``addr`` like a subroutine and return the post-state.

        Pushes ``sentinel`` as the return address, sets the requested argument
        registers and ``PC=addr``, then single-steps until the routine's final
        ``RTS`` pops the sentinel (``PC == sentinel``) or ``max_steps`` elapses.
        """
        self.set_regs(a=a, b=b, d=d, x=x, y=y, pc=addr)
        ops.push(self, sentinel)
        start = self.cycles
        self.stopped = self.waiting = self.stacked = False
        for _ in range(max_steps):
            if self.pc == sentinel or self.stopped or self.waiting:
                break
            st = self.step()
            if self._timer_on:
                self._tick(st.cycles)
        return State(*(getattr(self, name) for name in _STATE), self.cycles - start)

    def enable_timer(self, base: int = 0x1000) -> None:
        """Model the main timer, its registers in the 64 bytes at ``base``, and
        deliver its output-compare and overflow interrupts."""
        self.io_base = base & 0xFFFF
        self._timer_on = True
        self.on_read(self.io_base, self.io_base + 0x3F, self._timer_read)
        self.on_write(self.io_base, self.io_base + 0x3F, self._timer_write)

    def _timer_read(self, addr: int) -> int:
        off = addr - self.io_base
        if off in _REG8:
            return getattr(self, _REG8[off])
        word = off & ~1
        if word != _TCNT and word not in _TOC:
            return self.mem[addr]
        return (self.tcnt if word == _TCNT else self.toc[_TOC[word]]) >> (8 if off == word else 0)

    def _timer_write(self, addr: int, val: int) -> None:
        """TFLG1 and TFLG2 clear the bits written as ones; TCNT is read-only."""
        off = addr - self.io_base
        word, shift = off & ~1, 0 if off & 1 else 8
        if off in (_TFLG1, _TFLG2):
            setattr(self, _REG8[off], getattr(self, _REG8[off]) & ~val)
        elif off in _REG8:
            setattr(self, _REG8[off], val)
        elif word in _TOC:
            n = _TOC[word]
            self.toc[n] = self.toc[n] & 0xFF00 >> shift | val << shift
        elif word != _TCNT:
            self.mem[addr] = val

    def _tick(self, cycles: int) -> bool:
        """Count ``cycles`` bus cycles into TCNT, latch the compares and the overflow
        it passes, and take the highest-priority interrupt due; returns whether one was."""
        ticks, self._prescaled = divmod(self._prescaled + cycles, _PRESCALE[self.tmsk2 & 0x03])
        if ticks:
            old = self.tcnt
            for n, compare in self.toc.items():
                if (compare - old - 1) & 0xFFFF < ticks:
                    self.tflg1 |= _OCF[n]
            if old + ticks > 0xFFFF:
                self.tflg2 |= _TOF
            self.tcnt = (old + ticks) & 0xFFFF
        compares = self.tflg1 & self.tmsk1 & _OC_BITS
        if self.ccr & CC_I or not (compares or self.tflg2 & self.tmsk2 & _TOF):
            return False
        vector = next((_OC_VECTOR[n] for n, bit in _OCF.items() if compares & bit), _TOF_VECTOR)
        if not self.stacked:
            ops.push_context(self)
        self.ccr |= CC_I
        self.waiting = self.stacked = False
        self.pc = self.read16(vector)
        self.irq_counts[vector] = self.irq_counts.get(vector, 0) + 1
        return True

    def _next_irq(self) -> int | None:
        """Bus cycles until the timer requests an enabled interrupt; None if never."""
        if self.ccr & CC_I:
            return None
        ticks = [
            0 if self.tflg1 & bit else ((self.toc[n] - self.tcnt - 1) & 0xFFFF) + 1
            for n, bit in _OCF.items()
            if self.tmsk1 & bit
        ]
        if self.tmsk2 & _TOF:
            ticks.append(0 if self.tflg2 & _TOF else 0x10000 - self.tcnt)
        if not ticks:
            return None
        return max(min(ticks) * _PRESCALE[self.tmsk2 & 0x03] - self._prescaled, 0)

    def _sleep(self, until_cycles: int | None) -> bool:
        """Pass the time a waiting CPU sleeps, to its next interrupt or to
        ``until_cycles`` if that is sooner; returns whether it woke."""
        wait = self._next_irq()
        if until_cycles is not None and (wait is None or self.cycles + wait > until_cycles):
            wait = max(until_cycles - self.cycles, 0)
        if wait is None:
            return False
        self.cycles += wait
        return self._tick(wait)

    def run_until_irq(self, vector: int, count: int = 1, max_cycles: int = 10_000_000) -> str:
        """Run until ``vector`` has been taken ``count`` times (or cycles run out).

        Returns ``"irq"`` on success, ``"max_cycles"`` if the budget is hit, or
        ``"stop"`` at a ``STOP``.
        """
        if not self._timer_on:
            raise HC11Error("timer not enabled; call enable_timer() first")
        target = self.irq_counts.get(vector, 0) + count
        end = self.cycles + max_cycles
        while self.cycles < end:
            if self.waiting:
                if not self._sleep(end):
                    return "max_cycles"
            else:
                self._tick(self.step().cycles)
                if self.stopped:
                    return "stop"
            if self.irq_counts.get(vector, 0) >= target:
                return "irq"
        return "max_cycles"


class HD6303(HC11):
    """A Hitachi HD6301 / HD6303 CPU core: a CMOS 6801 with one opcode page.

    It adds ``XGDX`` (``$18``), ``SLP`` (``$1A``) and ``AIM``/``OIM``/``EIM``/``TIM``,
    and has no Y register and none of the 68HC11's other additions, whose opcodes
    are illegal here.  Cycle counts shared with the 68HC11 are the 68HC11's.
    """

    VECTORS = {
        0xFFEA: "IRQ2",
        0xFFEC: "CMI",
        0xFFEE: "TRAP",
        0xFFF0: "SCI",
        0xFFF2: "TOF",
        0xFFF4: "OCF",
        0xFFF6: "ICF",
        0xFFF8: "IRQ1",
        0xFFFA: "SWI",
        0xFFFC: "NMI",
        0xFFFE: "RESET",
    }
    SWI_VECTOR = 0xFFFA
    CONTEXT = ("pc", "x", "a", "b", "ccr")
    DECODE = _compile(ops.PAGE1_6303)
