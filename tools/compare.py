"""Run random programs on this checkout and on another, and report where they differ.

``python tools/compare.py OTHER_CHECKOUT --allow hc11:FDIV`` compares every register,
the decoded step and all of memory after each instruction.  A trial that diverges at
an operation ``--allow`` names is counted, not reported.
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

import m68hc11

REGISTERS = ("a", "b", "x", "y", "sp", "pc", "ccr", "cycles", "stopped", "waiting")
TIMER = ("tcnt", "toc", "tflg1", "tflg2", "tmsk1", "tmsk2", "irq_counts")
DECODED = ("pc", "opcode", "mnemonic", "cycles", "ea", "op", "mode", "value", "relative")
DERIVED = ("end", "kind", "target", "ref")
HOOKED = range(0x4000, 0x4100)
VARIANTS = ((False, False), (True, False), (False, True))


def load_reference(checkout: Path):
    """Import the package of another checkout beside this one's."""
    package = checkout / "m68hc11"
    spec = importlib.util.spec_from_file_location(
        "m68hc11_reference", package / "__init__.py", submodule_search_locations=[str(package)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def machine(cls, rng: random.Random, hooks: bool, timer: bool):
    """A CPU of random memory and registers, and the list its write hook appends to."""
    cpu = cls()
    cpu.load(rng.randbytes(0x10000), 0)
    cpu.set_regs(**{reg: rng.randrange(0x10000) for reg in ("d", "x", "y", "sp", "pc", "ccr")})
    written: list = []
    if hooks:
        cpu.on_read(HOOKED.start, HOOKED.stop - 1, lambda addr: addr * 7 & 0xFF)
        cpu.on_write(HOOKED.start, HOOKED.stop - 1, lambda *args: written.append(args))
    if timer:
        cpu.enable_timer()
        for addr in range(0x1016, 0x1027):
            cpu.write8(addr, rng.randrange(0x100))
    return cpu, written


def snapshot(cpu, step, written: list, timer: bool) -> dict:
    """Everything observable about ``cpu`` after ``step``."""
    names = REGISTERS + (TIMER if timer else ())
    seen = {name: getattr(cpu, name) for name in names}
    seen.update({f"step.{name}": getattr(step, name) for name in DECODED + DERIVED})
    seen["memory"] = bytes(cpu.mem)
    seen["written"] = list(written)
    return seen


def advance(cpu, timer: bool):
    """Execute one instruction; the step, or the error it raised as text."""
    seen = []
    cpu.set_trace(seen.append)
    try:
        if timer:
            cpu.run(max_steps=1)
        else:
            cpu.step()
    except Exception as err:  # pylint: disable=broad-exception-caught
        return f"{type(err).__name__}: {err}"
    return seen[0] if seen else "no step"


def trial(classes, seed: int, steps: int, hooks: bool, timer: bool):
    """Step a pair of machines together: ``(operation, difference)`` where they
    first differ, else None."""
    pair = [machine(cls, random.Random(seed), hooks, timer) for cls in classes]
    rng = random.Random(seed)
    for _ in range(steps):
        results = [advance(cpu, timer) for cpu, _ in pair]
        if isinstance(results[0], str) or isinstance(results[1], str):
            if results[0] != results[1]:
                return "error", f"{results[0]!r} != {results[1]!r}"
            where = rng.randrange(0x10000)
            for cpu, _ in pair:
                cpu.set_regs(pc=where)
            continue
        ours, theirs = (
            snapshot(cpu, st, written, timer)
            for (cpu, written), st in zip(pair, results, strict=False)
        )
        differ = [name for name in ours if ours[name] != theirs[name]]
        if differ:
            name = differ[0]
            shown = "" if name == "memory" else f" {ours[name]!r} != {theirs[name]!r}"
            return results[0].op, f"${results[0].pc:04X} {results[0].mnemonic}: {name}{shown}"
    return None


def main() -> int:
    """Compare, print what differed, and return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="the other checkout")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--allow", nargs="*", default=[], metavar="CPU:OP")
    args = parser.parse_args()
    reference = load_reference(args.reference)
    allowed: Counter = Counter()
    failures = []
    variants = [(name, hooks, timer) for name in ("HC11", "HD6303") for hooks, timer in VARIANTS]
    for name, hooks, timer in variants:
        classes = (getattr(m68hc11, name), getattr(reference, name))
        label = name + (" +hooks" if hooks else "") + (" +timer" if timer else "")
        for seed in tqdm(range(args.trials), desc=label, unit="trial"):
            found = trial(classes, seed, args.steps, hooks, timer)
            if found and f"{name.lower()}:{found[0]}" in args.allow:
                allowed[f"{label} {found[0]}"] += 1
            elif found:
                failures.append(f"{label} seed {seed}: {found[1]}")
    for what, count in sorted(allowed.items()):
        print(f"allowed: {what} in {count} trials")
    print("\n".join(failures[:40]) or "no unexpected differences")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
