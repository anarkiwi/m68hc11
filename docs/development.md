# Development

```sh
pip install -e ".[dev]"
pytest -n auto --dist=worksteal --cov=m68hc11 --cov-fail-under=85
ruff check . && black --check . && pylint m68hc11 tools tests && pysayme check --behaviour
```

## Layout

| Module | Holds |
| --- | --- |
| `m68hc11/ops.py` | what each opcode does, and the opcode maps `PAGE1`-`PAGE4`, `PAGE1_6303` |
| `m68hc11/cpu.py` | `HC11`, `HD6303`, `Step`, `State`: memory, decode, the run loop, the timer |
| `m68hc11/listing.py` | the disassembler |

A CPU class compiles its opcode maps once into `DECODE`. `step()` remembers what it
decoded at an address and reuses it while memory still holds the same bytes there, so
self-modifying code and direct writes to `cpu.mem` are safe. Addresses with a read hook
are decoded through the hook every time.

## Tools

- `python tools/bench.py` prints instructions per second for emulation (plain, traced,
  with the timer) and for disassembly.
- `python tools/compare.py OTHER_CHECKOUT` steps this checkout and another through the
  same random programs and reports the first difference in registers, decoded step or
  memory. Run it against the main checkout before merging a change to the core;
  `--allow hc11:FDIV` counts a divergence at a named operation instead of reporting it.
