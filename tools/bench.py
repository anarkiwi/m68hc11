"""Throughput of the emulator and the disassembler: ``python tools/bench.py``.

Runs a checksum loop that mixes addressing modes, calls and bit operations, then
lists a pseudo-random image, and prints instructions per second for each.
"""

from __future__ import annotations

import argparse
import random
import time

from tqdm import tqdm

import m68hc11

BASE = 0x8000
TABLE = 0x0200
ROWS = 0x100


def program() -> bytes:
    """The loop, assembled at ``BASE``; it walks ``ROWS`` bytes from ``TABLE``."""
    head = bytes.fromhex("CE0200")  # LDX #TABLE
    body = bytes.fromhex(
        "A600"  # LDAA 0,X
        "9B40"  # ADDA $40
        "9740"  # STAA $40
        "E601"  # LDAB 1,X
        "3D"  # MUL
        "D342"  # ADDD $42
        "DD42"  # STD $42
        "05"  # ASLD
        "790044"  # ROL $0044
        "144501"  # BSET $45,#$01
        "13458003"  # BRCLR $45,#$80,over the INC
        "7C0046"  # INC $0046
    )
    tail = bytes.fromhex("08 8C0300")  # INX ; CPX #TABLE+ROWS
    sub = bytes.fromhex("36 885A 1808 32 39")  # PSHA ; EORA #$5A ; INY ; PULA ; RTS
    loop = BASE + len(head)
    bne = loop + len(body) + 3 + len(tail)
    sub_at = bne + 3
    call = bytes([0xBD, sub_at >> 8, sub_at & 0xFF])
    return head + body + call + tail + bytes([0x26, (loop - bne - 2) & 0xFF, 0x39]) + sub


def machine() -> m68hc11.HC11:
    """A CPU with the loop and its table loaded."""
    cpu = m68hc11.HC11()
    cpu.load(program(), BASE)
    cpu.load(random.Random(0).randbytes(ROWS + 1), TABLE)
    return cpu


def rate(label: str, units: int, seconds: float) -> None:
    """Print one result line."""
    print(f"{label:<24} {units / seconds:>12,.0f} instructions/s")


def bench_run(calls: int, trace: bool, timer: bool) -> None:
    """Time ``calls`` runs of the loop."""
    cpu = machine()
    seen = [0]

    def count(_step) -> None:
        seen[0] += 1

    cpu.set_trace(count)
    cpu.call(BASE)
    per_call = seen[0]
    if not trace:
        cpu.set_trace(None)
    if timer:
        cpu.enable_timer()
    label = "run" + (" +trace" if trace else "") + (" +timer" if timer else "")
    start = time.perf_counter()
    for _ in tqdm(range(calls), desc=label, unit="call", leave=False):
        cpu.call(BASE)
    rate(label, calls * per_call, time.perf_counter() - start)


def bench_listing(size: int) -> None:
    """Time a sweep, a descent and their text over ``size`` pseudo-random bytes."""
    cpu = m68hc11.HC11()
    lo = 0x10000 - size
    cpu.load(random.Random(1).randbytes(size), lo)
    for label, decode in (
        ("linear", lambda: m68hc11.linear(cpu, lo, 0x10000)),
        ("descend", lambda: m68hc11.descend(cpu, range(lo, 0x10000, 16), spans=[(lo, 0x10000)])),
    ):
        start = time.perf_counter()
        lst = decode()
        rate(label, len(lst.insns), time.perf_counter() - start)
        start = time.perf_counter()
        m68hc11.text(lst)
        rate(f"{label} text", len(lst.insns), time.perf_counter() - start)


def main() -> None:
    """Run every benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=100, help="runs of the loop")
    parser.add_argument("--size", type=lambda s: int(s, 0), default=0x8000, help="image bytes")
    args = parser.parse_args()
    for trace, timer in ((False, False), (True, False), (False, True)):
        bench_run(args.calls, trace, timer)
    bench_listing(args.size)


if __name__ == "__main__":
    main()
