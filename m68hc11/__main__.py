"""``m68hc11 dis|xref IMAGE@BASE``: list a raw image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import HC11, HD6303, Extent, descend, equates, linear, text, xref_text

CPUS = {"hc11": HC11, "hd6303": HD6303}


def _addr(s: str) -> int:
    value = int(s.lstrip("$"), 16)
    if value > 0x10000:
        raise argparse.ArgumentTypeError(f"{s} is beyond $FFFF")
    return value


def _span(s: str):
    lo, plus, n = s.partition("+")
    if plus:
        return _addr(lo), _addr(lo) + _addr(n)
    lo, _, hi = s.partition(":")
    return _addr(lo), _addr(hi)


def _name(s: str):
    name, _, addr = s.partition("=")
    return _addr(addr), name


def main(argv=None) -> int:
    """Run the command line; returns the exit status."""
    parser = argparse.ArgumentParser(prog="m68hc11", description=__doc__)
    parser.add_argument("command", choices=("dis", "xref"))
    parser.add_argument("image", metavar="IMAGE@BASE", help="raw image and its hex address")
    parser.add_argument("--cpu", choices=CPUS, default="hc11")
    parser.add_argument("--entry", type=_addr, action="append", default=[], metavar="ADDR")
    parser.add_argument("--no-vectors", action="store_true", help="ignore the vector table")
    for kind in ("bytes", "words", "code", "string", "mixed"):
        parser.add_argument(f"--{kind}", type=_span, action="append", default=[], metavar="LO:HI")
    parser.add_argument("-D", dest="names", type=_name, action="append", default=[], metavar="N=A")
    parser.add_argument("--linear", type=_span, metavar="LO:HI", help="sweep, do not descend")
    args = parser.parse_args(argv)
    path, _, base = args.image.rpartition("@")
    try:
        data, base = Path(path).read_bytes(), _addr(base)
        cpu = CPUS[args.cpu]()
        cpu.load(data, base)
        end = base + len(data)
        extents = [
            Extent(lo, hi, kind)
            for kind in ("bytes", "words", "code", "string", "mixed")
            for lo, hi in getattr(args, kind)
        ]
        names = dict(args.names)
        if args.linear:
            lst = linear(cpu, *args.linear, extents=extents, names=names)
        else:
            table = min(cpu.VECTORS)
            if not args.no_vectors and base <= table and end == 0x10000:
                extents.append(Extent(table, end, "code"))
            lst = descend(cpu, args.entry, spans=[(base, end)], extents=extents, names=names)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(xref_text(lst) if args.command == "xref" else equates(lst) + text(lst), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
