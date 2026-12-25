"""Recursive-descent disassembly of a loaded image, and its listing as text.

``descend`` follows control flow from entry points through a CPU's own
decoder; ``text`` writes the result.  See ``docs/listing.md``.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import NamedTuple

__all__ = [
    "Extent",
    "Listing",
    "Row",
    "Xref",
    "default_labeler",
    "descend",
    "equates",
    "linear",
    "text",
    "xref_text",
]

KINDS = ("bytes", "words", "code", "string", "mixed")
#: A run of this many $FF bytes is erased memory, not ``STX $FFFF``.
ERASED = 8
ROW_BYTES = 16
ROW_CHARS = 64
MIXED_CHARS = 5
SHOWN_REFS = 8
DELIMITERS = sorted(map(chr, range(0x21, 0x7F)), key=lambda c: (c.isalnum(), c))


@dataclass(frozen=True)
class Extent:
    """``[start, end)`` is data: ``bytes``, ``words``, ``code`` (words that are
    code pointers, so entries), ``string``, or ``mixed`` (text among bytes)."""

    start: int
    end: int
    kind: str = "bytes"
    name: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"extent kind {self.kind!r} is not one of {', '.join(KINDS)}")
        if not 0 <= self.start < self.end <= 0x10000:
            raise ValueError(f"bad extent ${self.start:04X}-${self.end:04X}")
        if self.words and (self.end - self.start) % 2:
            raise ValueError(f"extent ${self.start:04X}-${self.end:04X} splits a word")

    @property
    def words(self) -> bool:
        """Whether it is listed as 16-bit words."""
        return self.kind in ("words", "code")


class Xref(NamedTuple):
    """The instruction or table word at ``pc`` refers to ``addr``: ``kind`` is
    ``call``, ``jump``, ``branch``, ``data`` or ``table``."""

    pc: int
    kind: str
    addr: int


class Row(NamedTuple):
    """``[start, end)`` of a listing: an instruction, or data of an extent or of
    none."""

    start: int
    end: int
    insn: object | None = None
    extent: Extent | None = None


@dataclass
class Listing:
    """What :func:`descend` or :func:`linear` found."""

    cpu: object
    spans: list[tuple[int, int]]
    insns: dict[int, object]  # {pc: Step}, ascending
    extents: list[Extent]
    entries: dict[int, str]  # {address: why}
    names: dict[int, str]  # the names given
    labels: dict[int, str] = field(default_factory=dict)  # those and the generated
    xrefs: dict[int, list[Xref]] = field(default_factory=dict)  # {address: its references}
    unresolved: list[int] = field(default_factory=list)  # indexed jumps and calls
    external: dict[int, str] = field(default_factory=dict)  # {address reached, not decoded: why}

    def rows(self, cuts: Iterable[int] = ()) -> list[Row]:
        """The rows of the spans, ascending; data is cut at labels and at ``cuts``.
        An instruction that starts inside another has a row too."""
        cut_at = sorted({*self.labels, *cuts})
        items = [Row(pc, st.end, st) for pc, st in self.insns.items()]
        items += [Row(e.start, e.end, None, e) for e in self.extents]
        items.sort(key=lambda r: r.start)
        rows: list[Row] = []

        def data(lo: int, hi: int, extent: Extent | None) -> None:
            inside = cut_at[bisect_left(cut_at, lo + 1) : bisect_left(cut_at, hi)]
            if extent and extent.words:
                inside = [a for a in inside if (a - lo) % 2 == 0]
            for start, end in pairwise([lo, *inside, hi]):
                rows.append(Row(start, end, None, extent))

        for lo, hi in self.spans:
            at = lo
            for row in items[bisect_left(items, lo, key=lambda r: r.start) :]:
                if row.start >= hi:
                    break
                if row.start > at:
                    data(at, row.start, None)
                if row.insn:
                    rows.append(row)
                else:
                    data(row.start, row.end, row.extent)
                at = max(at, row.end)
            if at < hi:
                data(at, hi, None)
        return rows


def default_labeler(addr: int, kinds: set[str], code: bool) -> str:
    """``sub_XXXX`` for a call's target, ``loc_XXXX`` for other code, ``dat_XXXX``
    for data."""
    prefix = "dat" if not code else "sub" if "call" in kinds else "loc"
    return f"{prefix}_{addr:04X}"


def _spans(spans, extents) -> list[tuple[int, int]]:
    spans = sorted(spans) if spans else [(0, 0x10000)]
    for lo, hi in spans:
        if not 0 <= lo < hi <= 0x10000:
            raise ValueError(f"bad span ${lo:04X}-${hi:04X}")
    for (_, a), (b, _) in pairwise(spans):
        if a > b:
            raise ValueError(f"spans overlap at ${b:04X}")
    for e, f in pairwise(extents):
        if e.end > f.start:
            raise ValueError(f"extents overlap at ${f.start:04X}")
    for e in extents:
        if not any(lo <= e.start and e.end <= hi for lo, hi in spans):
            raise ValueError(f"extent ${e.start:04X}-${e.end:04X} is outside the spans")
    return spans


def _finish(lst: Listing, tables: Iterable[Xref], labeler) -> Listing:
    """Order the instructions, then collect the references and labels they imply."""
    lst.insns = dict(sorted(lst.insns.items()))
    xrefs = defaultdict(list)
    for ref in tables:
        xrefs[ref.addr].append(ref)
    for pc, st in lst.insns.items():
        if st.target is not None:
            xrefs[st.target].append(Xref(pc, st.kind, st.target))
        elif st.kind in ("call", "jump"):
            lst.unresolved.append(pc)
        if st.ref is not None:
            xrefs[st.ref].append(Xref(pc, "data", st.ref))
    lst.xrefs = {a: sorted(xrefs[a]) for a in sorted(xrefs)}
    labels = {}
    for addr, refs in lst.xrefs.items():
        if any(lo <= addr < hi for lo, hi in lst.spans):
            kinds = {r.kind for r in refs}
            code = addr in lst.insns
            labels[addr] = labeler(addr, kinds, code) or default_labeler(addr, kinds, code)
    labels.update((e.start, e.name) for e in lst.extents if e.name)
    labels.update(lst.names)
    lst.labels = dict(sorted(labels.items()))
    return lst


def descend(
    cpu,
    entries: Iterable[int] | dict[int, str] = (),
    *,
    spans: Sequence[tuple[int, int]] = (),
    extents: Iterable[Extent] = (),
    refs: Iterable[tuple[int, int]] = (),
    names: dict[int, str] | None = None,
    labeler: Callable[[int, set[str], bool], str | None] = default_labeler,
) -> Listing:
    """Decode what control flow reaches from ``entries`` in ``cpu``'s memory.

    ``spans`` are the ``[lo, hi)`` loaded (default the whole address space); nothing outside
    them, or in ``extents``, is decoded.  ``refs`` are ``(source, target)``
    pointers the decoder cannot see: each target is an entry, as is each word but
    $FFFF of a ``code`` extent.
    """
    extents = sorted(extents, key=lambda e: e.start)
    spans = _spans(spans, extents)
    tables = [Xref(src, "table", to) for src, to in refs]
    tables += [
        Xref(a, "table", cpu.read16(a))
        for e in extents
        if e.kind == "code"
        for a in range(e.start, e.end, 2)
        if cpu.read16(a) != 0xFFFF
    ]
    why = {ref.addr: "table" for ref in tables}
    why.update(entries if isinstance(entries, dict) else dict.fromkeys(entries, "entry"))
    lst = Listing(cpu, spans, {}, extents, dict(sorted(why.items())), dict(names or {}))

    state = bytearray(b"\1") * 0x10000
    for lo, hi in spans:
        state[lo:hi] = bytes(hi - lo)
    for e in extents:
        state[e.start : e.end] = b"\2" * (e.end - e.start)
    erased = b"\xff" * ERASED
    work = list(why)
    while work:
        pc = work.pop()
        while pc not in lst.insns:
            if pc > 0xFFFF or state[pc]:
                lst.external[pc] = "outside" if pc > 0xFFFF or state[pc] == 1 else "data"
                break
            if cpu.mem.startswith(erased, pc):
                lst.external[pc] = "erased"
                break
            st = cpu.disassemble(pc)
            if st.kind == "illegal" or st.op == "TEST":
                lst.external[pc] = "illegal"
                break
            if st.end > 0x10000 or any(state[pc : st.end]):
                lst.external[pc] = "cut"
                break
            lst.insns[pc] = st
            if st.target is not None:
                work.append(st.target)
            if st.kind in ("jump", "return"):
                break
            pc = st.end
    lst.external = dict(sorted(lst.external.items()))
    return _finish(lst, tables, labeler)


def linear(cpu, lo: int, hi: int, *, extents=(), names=None, labeler=default_labeler) -> Listing:
    """Decode ``[lo, hi)`` one instruction after another; a byte that starts none is
    data."""
    extents = sorted(extents, key=lambda e: e.start)
    spans = _spans([(lo, hi)], extents)
    lst = Listing(cpu, spans, {}, extents, {}, dict(names or {}))
    bounds = [(e.start, e.end) for e in extents] + [(hi, hi)]
    pc = lo
    for stop, resume in bounds:
        while pc < stop:
            st = cpu.disassemble(pc)
            if st.kind == "illegal" or st.end > stop:
                pc += 1
            else:
                lst.insns[pc] = st
                pc = st.end
        pc = resume
    return _finish(lst, (), labeler)


def _data_lines(mem: bytes, row: Row):
    """``(address, directive, operand)`` of a data row's lines; ``FCB`` operands carry
    their characters."""
    lo, hi = row.start, row.end
    kind = row.extent.kind if row.extent else "mixed"
    if kind in ("words", "code"):
        step = 2 if kind == "code" else ROW_BYTES
        for a in range(lo, hi, step):
            words = range(a, min(a + step, hi), 2)
            yield a, "FDB", ",".join(f"${mem[w] << 8 | mem[w + 1]:04X}" for w in words)
        return
    chars = {"bytes": 0, "string": 1}.get(kind, MIXED_CHARS)
    pattern = rb"(?s)(.)\1{%d,}" % (ROW_BYTES - 1)
    if chars:
        pattern += rb"|(?P<text>[ -~]{%d,})" % chars

    def plain(start: int, end: int):
        for a in range(start, end, ROW_BYTES):
            chunk = mem[a : min(a + ROW_BYTES, end)]
            shown = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in chunk)
            yield a, "FCB", ",".join(f"${b:02X}" for b in chunk) + f"  |{shown}|"

    at = lo
    for m in re.finditer(pattern, mem[lo:hi]):
        start, end = lo + m.start(), lo + m.end()
        yield from plain(at, start)
        if chars and m["text"]:
            for a in range(start, end, ROW_CHARS):
                shown = mem[a : min(a + ROW_CHARS, end)].decode("ascii")
                quote = [c for c in DELIMITERS if c not in shown][0]
                yield a, "FCC", f"{quote}{shown}{quote}"
        else:
            yield start, "FILL", f"${mem[start]:02X},{end - start}"
        at = end
    yield from plain(at, hi)


def text(
    lst: Listing,
    *,
    comments: dict[int, str] | None = None,
    notes: dict[int, str] | None = None,
    blocks: dict[int, Sequence[str]] | None = None,
    pointers: Iterable[int] | None = None,
) -> str:
    """The listing: ``ADDR  BYTES  INSTRUCTION  ; notes``, a line above each label.

    ``comments`` ``{address: text}`` describe labels, there and where they are
    used; ``notes`` go on the row at an address and ``blocks`` (lines) above it.
    A vector without a note has its source's name.
    A 16-bit immediate that equals a label is taken for it, unless ``pointers``
    is given and does not hold it.

    Raises ``ValueError`` for a note or block at an address without a row.
    """
    comments, notes, blocks = comments or {}, notes or {}, blocks or {}
    known = lst.labels if pointers is None else lst.labels.keys() & set(pointers)
    mem = bytes(lst.cpu.mem)
    out: list[str] = []

    def named(addr: int) -> str:
        about = comments.get(addr)
        return lst.labels[addr] + (f" ({about})" if about else "")

    def line(addr: int, raw: str, op: str, arg: str, *remarks: str | None) -> None:
        remark = "  ".join(filter(None, remarks))
        body = f"{addr:04X}  {raw:<14}  {op:<5} {arg}"
        out.append((f"{body:<44} ; {remark}" if remark else body).rstrip())

    def head(addr: int) -> None:
        refs = lst.xrefs.get(addr, ())
        if addr in blocks or addr in lst.names or any(r.kind == "call" for r in refs):
            out.append("")
        out.extend(f"; {ln}".rstrip() for ln in blocks.get(addr, ()))
        if addr not in lst.labels:
            return
        shown = ", ".join(f"${r.pc:04X}" for r in refs[:SHOWN_REFS])
        more = f" (+{len(refs) - SHOWN_REFS})" if len(refs) > SHOWN_REFS else ""
        remark = "  ".join(filter(None, (comments.get(addr), shown and f"<- {shown}{more}")))
        out.append(f"{lst.labels[addr]}:" + (f"  ; {remark}" if remark else ""))

    rows = lst.rows({*notes, *blocks})
    missing = {*notes, *blocks} - {r.start for r in rows}
    if missing:
        raise ValueError("no row at " + ", ".join(f"${a:04X}" for a in sorted(missing)))
    owner = None
    for row in rows:
        head(row.start)
        note = notes.get(row.start)
        st = row.insn
        if st is None:
            for addr, op, arg in _data_lines(mem, row):
                remark = ""
                if row.extent and row.extent.kind == "code":
                    to = mem[addr] << 8 | mem[addr + 1]
                    remark = named(to) if to in lst.labels else ""
                    note = note or lst.cpu.VECTORS.get(addr)
                line(addr, "", op, arg, remark, note)
                note = None
            continue
        used = [a for a in (st.target, st.ref) if a in lst.labels]
        if st.mode == "imm16" and st.value in known:
            used.append(st.value)
        inside = f"inside ${owner.pc:04X}" if owner and row.start < owner.end else None
        if not inside:
            owner = st
        arg = st.mnemonic[len(st.op) + 1 :]
        line(row.start, st.opcode.hex(" ").upper(), st.op, arg, *map(named, used), inside, note)
    return "\n".join(out).lstrip("\n") + "\n"


def equates(
    lst: Listing, addrs: Iterable[int] | None = None, comments: dict[int, str] | None = None
) -> str:
    """``NAME EQU $ADDR  ; comment`` for the labels at ``addrs``: by default those
    that head no row, being outside the spans or inside an instruction or word."""
    if addrs is None:
        addrs = lst.labels.keys() - {r.start for r in lst.rows()}
        addrs = sorted(addrs)
    out = []
    for a in addrs:
        about = (comments or {}).get(a)
        out.append(f"{lst.labels[a]:<16} EQU   ${a:04X}" + (f"  ; {about}" if about else ""))
    return "".join(ln + "\n" for ln in out)


def xref_text(lst: Listing) -> str:
    """``ADDR LABEL <- PC:OP, ...`` for every address referred to, ``OP`` the
    instruction (``FDB`` for a table word)."""

    def source(ref: Xref) -> str:
        st = None if ref.kind == "table" else lst.insns[ref.pc]
        return f"{ref.pc:04X}:" + (st.op if st else "FDB")

    return "".join(
        f"{a:04X} {lst.labels.get(a, ''):<16} <- {', '.join(map(source, refs))}\n"
        for a, refs in lst.xrefs.items()
    )
