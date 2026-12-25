"""Recursive descent, references, labels and listing text on small made-up programs."""

import re

import pytest

from m68hc11 import HC11, HD6303, Extent, Xref, descend, equates, linear, text, xref_text
from m68hc11.__main__ import main

BASE = 0x8000
# fmt: off
CODE = bytes([
    0xBD, 0x80, 0x10,        # 8000 JSR $8010
    0xB6, 0x80, 0x20,        # 8003 LDAA $8020
    0x27, 0x02,              # 8006 BEQ $800A
    0x97, 0x40,              # 8008 STAA $40
    0xCE, 0x80, 0x20,        # 800A LDX #$8020
    0x6E, 0x00,              # 800D JMP $00,X
    0xFF,                    # 800F
    0x12, 0x41, 0x80, 0x01,  # 8010 BRSET $41,#$80,$8015
    0x39,                    # 8014 RTS
    0x20, 0xFE,              # 8015 BRA $8015
])
# fmt: on


def load(data=CODE, cpu=HC11, base=BASE):
    """A CPU with ``data`` loaded at ``base``."""
    c = cpu()
    c.load(data, base)
    return c


def trace(data=CODE, entries=(BASE,), cpu=HC11, **kw):
    """Descend through ``data`` from ``entries``."""
    kw.setdefault("spans", [(BASE, BASE + 0x40)])
    return descend(load(data, cpu), entries, **kw)


@pytest.mark.parametrize(
    "cpu, data, mode, kind, target, ref, value",
    [
        (HC11, "BD1234", "ext", "call", 0x1234, None, None),
        (HC11, "9D40", "dir", "call", 0x40, None, None),
        (HC11, "AD05", "idx", "call", None, None, None),
        (HC11, "18AD05", "idx", "call", None, None, None),
        (HC11, "8DFE", "rel", "call", BASE, None, None),
        (HC11, "7E1234", "ext", "jump", 0x1234, None, None),
        (HC11, "6E05", "idx", "jump", None, None, None),
        (HC11, "2000", "rel", "jump", BASE + 2, None, None),
        (HC11, "2600", "rel", "branch", BASE + 2, None, None),
        (HC11, "124180FC", "brdir", "branch", BASE, 0x41, None),
        (HC11, "1E4180FC", "bridx", "branch", BASE, None, None),
        (HC11, "144180", "bdir", "seq", None, 0x41, None),
        (HC11, "39", "inh", "return", None, None, None),
        (HC11, "3B", "inh", "return", None, None, None),
        (HC11, "3F", "inh", "seq", None, None, None),
        (HC11, "FD1234", "ext", "seq", None, 0x1234, None),
        (HC11, "A705", "idx", "seq", None, None, None),
        (HC11, "CC1234", "imm16", "seq", None, None, 0x1234),
        (HC11, "8612", "imm8", "seq", None, None, 0x12),
        (HC11, "41", "", "illegal", None, None, None),
        (HD6303, "710F40", "immdir", "seq", None, 0x40, 0x0F),
        (HD6303, "610F40", "immidx", "seq", None, None, 0x0F),
        (HD6303, "18", "inh", "seq", None, None, None),
    ],
)
def test_step_operand(cpu, data, mode, kind, target, ref, value):
    data = bytes.fromhex(data)
    st = load(data, cpu).disassemble(BASE)
    assert (st.mode, st.kind, st.target, st.ref, st.value) == (mode, kind, target, ref, value)
    assert st.end == BASE + len(data)


def test_step_and_disassemble_agree():
    cpu = load(bytes.fromhex("124180FC"))
    decoded = cpu.disassemble(BASE)
    cpu.pc = BASE
    assert cpu.step() == decoded


def test_descend_follows_flow():
    lst = trace()
    assert list(lst.insns) == [
        *(0x8000, 0x8003, 0x8006, 0x8008, 0x800A, 0x800D),
        *(0x8010, 0x8014, 0x8015),
    ]
    assert lst.unresolved == [0x800D]
    assert not lst.external
    assert lst.labels == {
        0x800A: "loc_800A",
        0x8010: "sub_8010",
        0x8015: "loc_8015",
        0x8020: "dat_8020",
    }
    assert lst.xrefs[0x8010] == [Xref(0x8000, "call", 0x8010)]
    assert lst.xrefs[0x8015] == [Xref(0x8010, "branch", 0x8015), Xref(0x8015, "jump", 0x8015)]
    assert lst.xrefs[0x41] == [Xref(0x8010, "data", 0x41)]


def test_descend_defaults_to_the_whole_address_space():
    assert trace(spans=()).labels[0x40] == "dat_0040"


@pytest.mark.parametrize(
    "data, external",
    [
        ("7E1234", {0x1234: "outside"}),
        ("0141", {BASE + 1: "illegal"}),
        ("0100", {BASE + 1: "illegal"}),
        ("01" + "FF" * 8, {BASE + 1: "erased"}),
        ("7E8020", {0x8020: "data"}),
        ("207D" + "00" * 0x7D + "01CC12", {0x807F: "outside"}),
    ],
)
def test_descend_stops(data, external):
    lst = trace(bytes.fromhex(data), extents=[Extent(0x8020, 0x8030)])
    assert lst.external == external


def test_an_instruction_into_data_is_not_decoded():
    lst = trace(bytes.fromhex("01CC1234"), extents=[Extent(0x8003, 0x8004)])
    assert list(lst.insns) == [BASE]
    assert lst.external == {BASE + 1: "cut"}


def test_descend_ends_at_the_top_of_memory():
    cpu = HC11()
    cpu.load(b"\x01\xcc", 0xFFFE)
    lst = descend(cpu, [0xFFFE])
    assert list(lst.insns) == [0xFFFE]
    cpu.load(b"\x01\x01", 0xFFFE)
    assert descend(cpu, [0xFFFE]).external == {0x10000: "outside"}


def test_tables_and_refs_are_entries():
    data = bytes.fromhex("39398000FFFF80083901")
    lst = trace(data, {0x8000: "start"}, extents=[Extent(0x8002, 0x8008, "code", "table")])
    assert list(lst.insns) == [0x8000, 0x8008]
    assert lst.entries == {0x8000: "start", 0x8008: "table"}
    assert lst.xrefs[0x8008] == [Xref(0x8006, "table", 0x8008)]
    lst = trace(data, refs=[(0x8009, 0x8001)])
    assert lst.labels[0x8001] == "loc_8001"
    assert xref_text(lst) == "8001 loc_8001         <- 8009:FDB\n"


def test_overlapping_instructions_both_have_rows():
    # BRN hides the CLC in its operand from the fall-through path.
    lst = trace(bytes.fromhex("210C39"), [BASE, BASE + 1])
    assert [(r.start, r.end) for r in lst.rows()][:3] == [
        (0x8000, 0x8002),
        (0x8001, 0x8002),
        (0x8002, 0x8003),
    ]
    assert re.search(r"8001  0C +CLC +; inside \$8000\n", text(lst))


def test_linear_resynchronises():
    lst = linear(
        load(bytes.fromhex("0141AABB01CC")), BASE, BASE + 6, extents=[Extent(0x8002, 0x8004)]
    )
    assert list(lst.insns) == [0x8000, 0x8004]
    assert [(r.start, r.end) for r in lst.rows()] == [
        (0x8000, 0x8001),
        (0x8001, 0x8002),
        (0x8002, 0x8004),
        (0x8004, 0x8005),
        (0x8005, 0x8006),
    ]


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"spans": [(5, 5)]}, "bad span"),
        ({"spans": [(0, 9), (8, 12)]}, "spans overlap"),
        ({"spans": [(0, 9)], "extents": [Extent(8, 12)]}, "outside the spans"),
        ({"extents": [Extent(0, 9), Extent(8, 12)]}, "extents overlap"),
    ],
)
def test_bad_ranges(kw, message):
    with pytest.raises(ValueError, match=message):
        descend(HC11(), **kw)


@pytest.mark.parametrize(
    "args, message", [((0, 2, "x"), "kind"), ((3, 3), "bad extent"), ((0, 3, "words"), "word")]
)
def test_bad_extents(args, message):
    with pytest.raises(ValueError, match=message):
        Extent(*args)


def test_text_of_code():
    lst = trace(names={BASE: "start", 0x40: "tempo"}, spans=[(BASE, 0x8017)])
    out = text(
        lst,
        comments={0x40: "beats", BASE: "entry"},
        notes={0x8014: "done"},
        blocks={BASE: ["Title", ""]},
    )
    assert out.splitlines()[:4] == [
        "; Title",
        ";",
        "start:  ; entry",
        "8000  BD 80 10        JSR   $8010            ; sub_8010",
    ]
    assert "8008  97 40           STAA  $40              ; tempo (beats)\n" in out
    assert "loc_800A:  ; <- $8006\n" in out
    assert "\n\nsub_8010:  ; <- $8000\n" in out
    assert "8010  12 41 80 01     BRSET $41,#$80,$8015   ; loc_8015\n" in out
    assert "8014  39              RTS                    ; done\n" in out
    assert equates(lst) == "tempo            EQU   $0040\n"
    assert equates(lst, [0x40], {0x40: "beats"}) == "tempo            EQU   $0040  ; beats\n"


def test_text_counts_the_references_it_does_not_show():
    data = b"".join(bytes([0xBD, 0x80, 0x30]) for _ in range(10)) + b"\x39"
    lst = trace(data + bytes(0x30 - len(data)) + b"\x39")
    assert "$8015 (+2)\n" in text(lst)


def test_text_immediates():
    lst = trace()
    assert re.search(r"LDX +#\$8020 +; dat_8020\n", text(lst))
    assert not re.search(r"LDX +#\$8020 +;", text(lst, pointers=[0x8010]))


def test_text_of_data():
    data = b'say "hi"\x00' + bytes(20) + b"\x12\x34\x80\x00\x01abcdef\x02"
    extents = [
        Extent(0x8000, 0x8009, "string", "greeting"),
        Extent(0x8009, 0x801D, "bytes"),
        Extent(0x801D, 0x8021, "words"),
    ]
    lst = trace(data, (), extents=extents, spans=[(BASE, 0x8029)])
    rows = [(ln[:4], *ln[22:].split(None, 1)) for ln in text(lst).splitlines()[1:]]
    assert rows == [
        ("8000", "FCC", '!say "hi"!'),
        ("8008", "FCB", "$00  |.|"),
        ("8009", "FILL", "$00,20"),
        ("801D", "FDB", "$1234,$8000"),
        ("8021", "FCB", "$01  |.|"),
        ("8022", "FCC", "!abcdef!"),
        ("8028", "FCB", "$02  |.|"),
    ]


def test_words_are_cut_between_words_only():
    data = bytes.fromhex("B68011B68012390000") + bytes(0x20)
    lst = trace(data, extents=[Extent(0x8010, 0x8020, "words")])
    assert [r.start for r in lst.rows() if r.extent] == [0x8010, 0x8012]
    assert "dat_8011" in equates(lst)


@pytest.mark.parametrize("kw", [{"notes": {0x8001: "x"}}, {"blocks": {0x8001: ["x"]}}])
def test_a_remark_needs_a_row(kw):
    with pytest.raises(ValueError, match=r"no row at \$8001"):
        text(trace(), **kw)


@pytest.mark.parametrize("cpu", [HC11, HD6303])
def test_vectors(cpu):
    table = min(cpu.VECTORS)
    c = cpu()
    c.load(b"\x39", 0x9000)
    c.load(b"\xff" * (0xFFFE - table) + b"\x90\x00", table)
    lst = descend(c, spans=[(0x9000, 0x10000)], extents=[Extent(table, 0x10000, "code")])
    assert re.search(r"FFFE +FDB +\$9000 +; loc_9000  RESET\n", text(lst))
    assert re.search(r"FFF6 +FDB +\$FFFF +; note\n", text(lst, notes={0xFFF6: "note"}))
    assert list(cpu.VECTORS) == list(range(table, 0x10000, 2))


@pytest.fixture(name="image")
def fixture_image(tmp_path):
    """A small image on disk."""
    path = tmp_path / "rom.bin"
    path.write_bytes(CODE.ljust(0x7FFE, b"\xff") + b"\x80\x00")
    return f"{path}@{BASE:X}"


def test_cli(image, capsys):
    assert main(["dis", image, "-D", "start=8000", "--bytes", "8020+10"]) == 0
    out = capsys.readouterr().out
    assert "start:  ; <- $FFFE\n" in out and "JSR   $8010" in out
    assert main(["xref", image]) == 0
    assert "8010 sub_8010         <- 8000:JSR\n" in capsys.readouterr().out
    assert main(["dis", image, "--linear", "8014:8017"]) == 0
    assert re.findall(r"^\d{4}  .{14}  (\S+)", capsys.readouterr().out, re.M) == ["RTS", "BRA"]
    assert main(["dis", image, "--no-vectors", "--cpu", "hd6303", "--entry", "$8014"]) == 0
    assert "BRSET" not in capsys.readouterr().out


@pytest.mark.parametrize("args", [["missing@8000"], ["--entry", "20000"], ["--words", "8000:8003"]])
def test_cli_errors(image, args, capsys):
    argv = ["dis", *args] if "@" in args[0] else ["dis", image, *args]
    with pytest.raises(SystemExit):
        main(argv)
    assert "error:" in capsys.readouterr().err
