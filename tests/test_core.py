"""Core behaviours: division edges, interrupts, WAI and the timer, hooks, decode, loading."""

import pytest

import m68hc11

TOC2 = 0x1018
TMSK1 = 0x1022
TMSK2 = 0x1024
OC2_BIT = 0x40
OC2_VEC = 0xFFE6
TOF_VEC = 0xFFDE
# LDAA #$40 ; STAA $1023 ; RTI
OC2_HANDLER = bytes.fromhex("8640B710233B")


def _cpu(program, base=0x0100, cls=m68hc11.HC11, **regs):
    c = cls()
    c.load(bytes(program), base)
    c.set_regs(pc=base, **regs)
    return c


def _oc2_machine(program, toc2, prescale=0):
    c = m68hc11.HC11()
    c.enable_timer()
    c.load(bytes(program), 0x0100)
    c.load(OC2_HANDLER, 0x3000)
    c.write16(OC2_VEC, 0x3000)
    c.write8(TMSK2, prescale)
    c.write16(TOC2, toc2)
    c.write8(TMSK1, OC2_BIT)
    c.set_regs(pc=0x0100, sp=0x01FF, ccr=0)
    return c


def test_fdiv_overflow_when_numerator_not_less_than_denominator():
    c = _cpu([0x03], d=0x8000, x=0x4000, ccr=0)
    c.step()
    assert c.x == 0xFFFF
    assert c.ccr & m68hc11.CC_V
    assert not c.ccr & m68hc11.CC_C
    assert not c.ccr & m68hc11.CC_Z


def test_fdiv_by_zero_sets_carry_and_overflow():
    c = _cpu([0x03], d=0x1234, x=0, ccr=0)
    c.step()
    assert c.x == 0xFFFF
    assert c.ccr & m68hc11.CC_C
    assert c.ccr & m68hc11.CC_V


def test_fdiv_normal_quotient_and_remainder():
    c = _cpu([0x03], d=0x4000, x=0x8000, ccr=0)
    c.step()
    assert c.x == 0x8000
    assert c.d == 0
    assert not c.ccr & (m68hc11.CC_V | m68hc11.CC_C)


def test_idiv_by_zero_sets_carry_not_overflow():
    c = _cpu([0x02], d=0x1234, x=0, ccr=m68hc11.CC_V)
    c.step()
    assert c.x == 0xFFFF
    assert c.ccr & m68hc11.CC_C
    assert not c.ccr & m68hc11.CC_V


def test_hd6303_swi_stacks_seven_bytes_through_fffa_and_rti_restores():
    c = _cpu([0x3F], cls=m68hc11.HD6303, sp=0x01FF, a=0x12, b=0x34, x=0x5678, ccr=0)
    c.write16(0xFFFA, 0x3000)
    c.write16(0xFFF6, 0x4000)
    c.load(b"\x3b", 0x3000)
    c.step()
    assert c.pc == 0x3000
    assert c.sp == 0x01FF - 7
    assert c.ccr & m68hc11.CC_I
    c.set_regs(a=0xEE, b=0xDD, x=0xCCCC)
    c.step()
    assert c.pc == 0x0101
    assert c.sp == 0x01FF
    assert (c.a, c.b, c.x) == (0x12, 0x34, 0x5678)


def test_hc11_swi_stacks_nine_bytes_through_fff6_and_rti_restores():
    c = _cpu([0x3F], sp=0x01FF, a=0x12, b=0x34, x=0x5678, y=0x9ABC, ccr=0)
    c.write16(0xFFF6, 0x3000)
    c.write16(0xFFFA, 0x4000)
    c.load(b"\x3b", 0x3000)
    c.step()
    assert c.pc == 0x3000
    assert c.sp == 0x01FF - 9
    assert c.ccr & m68hc11.CC_I
    c.set_regs(a=0xEE, b=0xDD, x=0xCCCC, y=0xBBBB)
    c.step()
    assert c.pc == 0x0101
    assert c.sp == 0x01FF
    assert (c.a, c.b, c.x, c.y) == (0x12, 0x34, 0x5678, 0x9ABC)


def test_wai_woken_by_oc2_stacks_context_once():
    # WAI ; NOP ; NOP
    c = _oc2_machine([0x3E, 0x01, 0x01], toc2=0x0040)
    assert c.run_until_irq(OC2_VEC, 1, max_cycles=1000) == "irq"
    assert c.pc == 0x3000
    assert c.sp == 0x01FF - 9
    c.run(until_pc=0x0102)
    assert c.sp == 0x01FF
    assert c.pc == 0x0102


def test_wai_sleep_timing_is_exact_with_prescaler():
    c = _oc2_machine([0x3E, 0x01, 0x01], toc2=0x0004, prescale=3)
    assert c.run_until_irq(OC2_VEC, 1, max_cycles=1000) == "irq"
    assert c.tcnt == 4
    assert c.cycles == 64


def test_compare_equal_to_current_count_needs_full_wrap():
    c = _oc2_machine([0x3E], toc2=0)
    assert c.run_until_irq(OC2_VEC, 1, max_cycles=100_000) == "irq"
    assert c.cycles == 0x10000


def test_run_until_irq_budget_ends_sleep_at_max_cycles():
    c = _oc2_machine([0x3E], toc2=0)
    assert c.run_until_irq(OC2_VEC, 1, max_cycles=1000) == "max_cycles"
    assert c.cycles == 1000


def test_timer_overflow_interrupt_wakes_wai():
    c = m68hc11.HC11()
    c.enable_timer()
    c.load(b"\x3e", 0x0100)
    c.set_regs(pc=0x0100, sp=0x01FF, ccr=0)
    c.tcnt = 0xFFF0
    c.write8(TMSK2, 0x80)
    c.write16(TOF_VEC, 0x3000)
    assert c.run_until_irq(TOF_VEC) == "irq"
    assert c.pc == 0x3000
    assert c.cycles == 16


def test_masked_wai_sleeps_to_until_cycles():
    c = _cpu([0x3E], ccr=m68hc11.CC_I)
    c.enable_timer()
    assert c.run(until_cycles=500) == "wai"
    assert c.cycles == 500


def test_masked_wai_without_limit_returns_after_its_own_cycles():
    c = _cpu([0x3E], ccr=m68hc11.CC_I)
    c.enable_timer()
    assert c.run() == "wai"
    assert c.cycles == 14


def test_wai_without_timer_returns_after_its_own_cycles():
    c = _cpu([0x3E], ccr=m68hc11.CC_I)
    assert c.run() == "wai"
    assert c.cycles == 14


def test_call_advances_timer():
    c = m68hc11.HC11()
    c.enable_timer()
    c.load(b"\x01" * 10 + b"\x39", 0x2000)
    st = c.call(0x2000)
    assert st.cycles == 25
    assert c.tcnt == 25


def test_stop_with_s_clear_stops():
    c = _cpu([0xCF], ccr=0)
    c.step()
    assert c.stopped is True


def test_run_returns_stop_at_stop():
    c = _cpu([0xCF], ccr=0)
    assert c.run() == "stop"


def test_stop_with_s_set_does_not_stop():
    c = _cpu([0xCF], ccr=m68hc11.CC_S)
    c.step()
    assert c.stopped is False


def test_first_read_hook_wins_on_overlap():
    c = m68hc11.HC11()
    c.mem[0x1200] = 0x77
    c.on_read(0x1000, 0x10FF, lambda a: 0x11)
    c.on_read(0x1080, 0x11FF, lambda a: 0x22)
    assert c.read8(0x1080) == 0x11
    assert c.read8(0x1100) == 0x22
    assert c.read8(0x1200) == 0x77


def test_first_write_hook_wins_on_overlap_and_memory_is_untouched():
    c = m68hc11.HC11()
    first, second = [], []
    c.on_write(0x1000, 0x10FF, lambda a, v: first.append((a, v)))
    c.on_write(0x1080, 0x11FF, lambda a, v: second.append((a, v)))
    c.write8(0x1080, 0xAA)
    c.write8(0x1100, 0xBB)
    c.write8(0x1200, 0xCC)
    assert first == [(0x1080, 0xAA)]
    assert second == [(0x1100, 0xBB)]
    assert c.mem[0x1080] == 0 and c.mem[0x1100] == 0
    assert c.mem[0x1200] == 0xCC


def test_code_executes_from_hooked_memory_reading_each_byte_once():
    # LDAA #$42 ; NOP
    rom = bytes.fromhex("864201")
    seen = []

    def hook(addr):
        seen.append(addr)
        return rom[addr - 0x8000] if addr - 0x8000 < len(rom) else 0x01

    c = m68hc11.HC11()
    c.load(b"\xc6\x99", 0x8000)
    c.on_read(0x8000, 0x80FF, hook)
    c.set_regs(pc=0x8000)
    step = c.step()
    assert c.a == 0x42
    assert step.opcode == b"\x86\x42"
    assert seen == [0x8000, 0x8001]


def test_decode_follows_write8_to_operand():
    c = _cpu([0x86, 0x11])
    c.step()
    assert c.a == 0x11
    c.write8(0x0101, 0x22)
    c.set_regs(pc=0x0100)
    c.step()
    assert c.a == 0x22


def test_decode_follows_direct_memory_mutation():
    c = _cpu([0x86, 0x11])
    c.step()
    c.mem[0x0100:0x0102] = b"\xc6\x33"
    c.set_regs(pc=0x0100)
    step = c.step()
    assert c.b == 0x33
    assert step.mnemonic == "LDAB #$33"


def test_decode_follows_read_hook_added_after_step():
    c = _cpu([0x01], base=0x0200)
    c.step()
    c.on_read(0x0200, 0x0200, lambda a: 0x4C)
    c.set_regs(pc=0x0200, a=0)
    step = c.step()
    assert c.a == 1
    assert step.op == "INCA"


def test_indexed_step_ea_tracks_index_register_and_earlier_step_is_kept():
    c = _cpu([0xA6, 0x05])
    c.mem[0x1005] = 0xAA
    c.mem[0x2005] = 0xBB
    c.set_regs(x=0x1000)
    s1 = c.step()
    assert s1.ea == 0x1005
    assert c.a == 0xAA
    c.set_regs(pc=0x0100, x=0x2000)
    s2 = c.step()
    assert s2.ea == 0x2005
    assert c.a == 0xBB
    assert s1.ea == 0x1005


def test_y_indexed_step():
    c = _cpu([0x18, 0xA6, 0x05], y=0x3000)
    step = c.step()
    assert step.ea == 0x3005
    assert step.index == "Y"
    assert step.mnemonic == "LDAA $05,Y"


def test_step_is_immutable():
    step = _cpu([0x01]).step()
    with pytest.raises(AttributeError):
        step.ea = 1


def test_illegal_opcode_disassembly():
    step = _cpu([0x41]).disassemble(0x0100)
    assert step.mnemonic == "???"
    assert step.kind == "illegal"
    assert step.op == ""
    assert step.opcode == b"\x41"


def test_illegal_page2_opcode_keeps_prefix_and_raises_without_moving_pc():
    c = _cpu([0x18, 0x00])
    assert c.disassemble(0x0100).opcode == b"\x18\x00"
    with pytest.raises(m68hc11.IllegalOpcode, match=r"\$1800"):
        c.step()
    assert c.pc == 0x0100


def test_instruction_wraps_at_top_of_memory():
    c = m68hc11.HC11()
    c.load(b"\x86\x7f", 0xFFFF)
    c.set_regs(pc=0xFFFF)
    step = c.step()
    assert c.a == 0x7F
    assert c.pc == 0x0001
    assert step.opcode == b"\x86\x7f"


def test_branch_target_wraps_at_top_of_memory():
    c = m68hc11.HC11()
    c.load(b"\x20\x02", 0xFFFD)
    assert c.disassemble(0xFFFD).target == 0x0001


def test_load_wraps_at_top_of_memory():
    c = m68hc11.HC11()
    c.load(b"\x86\x7f", 0xFFFF)
    assert c.mem[0xFFFF] == 0x86
    assert c.mem[0] == 0x7F


def test_load_rejects_more_than_64k():
    with pytest.raises(ValueError):
        m68hc11.HC11().load(bytes(0x10001), 0)


@pytest.mark.parametrize("data", [bytearray(b"\x01\x02\x03"), [1, 2, 3]], ids=["bytearray", "list"])
def test_load_accepts_other_byte_sequences(data):
    c = m68hc11.HC11()
    c.load(data, 0x0100)
    assert c.mem[0x0100:0x0103] == b"\x01\x02\x03"


def test_set_regs_a_overrides_d():
    c = m68hc11.HC11()
    c.set_regs(d=0x1234, a=0x56)
    assert c.a == 0x56
    assert c.b == 0x34


def test_set_regs_masks_values():
    c = m68hc11.HC11()
    c.set_regs(x=0x12345, a=0x1FF)
    assert c.x == 0x2345
    assert c.a == 0xFF


@pytest.mark.parametrize(
    "name, mask",
    [
        ("s", m68hc11.CC_S),
        ("x_irq", m68hc11.CC_X),
        ("h", m68hc11.CC_H),
        ("i", m68hc11.CC_I),
        ("n", m68hc11.CC_N),
        ("z", m68hc11.CC_Z),
        ("v", m68hc11.CC_V),
        ("c", m68hc11.CC_C),
    ],
)
def test_flag_property_round_trips(name, mask):
    c = m68hc11.HC11()
    c.set_regs(ccr=0)
    assert getattr(c, name) is False
    setattr(c, name, True)
    assert c.ccr == mask
    assert getattr(c, name) is True
    c.set_regs(ccr=0xFF)
    setattr(c, name, False)
    assert c.ccr == 0xFF ^ mask


def test_timer_registers_read_back_and_tcnt_is_read_only():
    c = m68hc11.HC11()
    c.enable_timer()
    c.tcnt = 0x1234
    c.write16(0x100E, 0xFFFF)
    c.write8(0x1022, 0x40)
    c.write8(0x1030, 0x5A)  # no timer register here: plain memory
    c.write8(0x101B, 0xCD)  # TOC3 low byte
    assert c.read16(0x100E) == 0x1234
    assert c.read8(0x1022) == 0x40
    assert c.read8(0x1030) == 0x5A and c.mem[0x1030] == 0x5A
    assert c.toc[3] == 0x00CD and c.read16(0x101A) == 0x00CD


def test_prefixed_instruction_executes_from_hooked_memory():
    c = m68hc11.HC11()
    rom = {0x8000: 0x18, 0x8001: 0x08}  # INY
    seen = []
    c.on_read(0x8000, 0x80FF, lambda a: seen.append(a) or rom[a])
    c.set_regs(pc=0x8000, y=0x00FF)
    assert c.step().opcode == b"\x18\x08"
    assert c.y == 0x0100 and seen == [0x8000, 0x8001]


def test_run_until_irq_reports_stop_and_exhausted_budget():
    c = m68hc11.HC11()
    c.enable_timer()
    c.load(b"\x01\x01\xcf", 0x0100)  # NOP ; NOP ; STOP
    c.set_regs(pc=0x0100, ccr=0x00)
    assert c.run_until_irq(0xFFE6, max_cycles=4) == "max_cycles"
    assert c.run_until_irq(0xFFE6) == "stop"


def test_reset_cycles():
    c = m68hc11.HC11()
    c.load(b"\x01", 0x0100)
    c.set_regs(pc=0x0100)
    c.step()
    assert c.cycles == 2
    c.reset_cycles()
    assert c.cycles == 0
