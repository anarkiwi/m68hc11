# Disassembly

```python
import m68hc11
from m68hc11 import Extent

cpu = m68hc11.HC11()  # or HD6303
cpu.load(image, 0x8000)
lst = m68hc11.descend(
    cpu,
    [0x8200],
    spans=[(0x8000, 0x10000)],
    extents=[Extent(0xFFD6, 0x10000, "code"), Extent(0x9000, 0x9040, "words", "pitch")],
    names={0x0040: "tempo", 0x8200: "tick"},
)
print(m68hc11.equates(lst) + m68hc11.text(lst, comments={0x0040: "beats per minute"}))
```

## `descend(cpu, entries=(), *, spans=(), extents=(), refs=(), names=None, labeler=default_labeler)`

Decodes with `cpu.disassemble` what control flow reaches, and returns a `Listing`.

- `entries`: addresses, or `{address: why}`.
- `spans`: the `[lo, hi)` loaded, default all 64 KB. Nothing outside is decoded.
- `extents`: `Extent(start, end, kind="bytes", name=None)`, data that is never decoded:

  | Kind | Listed as |
  | --- | --- |
  | `bytes` | `FCB`, the characters beside it |
  | `words` | `FDB` |
  | `code` | `FDB`, one to a line: code pointers, each an entry (but `$FFFF`) |
  | `string` | `FCC`, `FCB` for what does not print |
  | `mixed` | `FCC` for five or more printable bytes, else `FCB` |

- `refs`: `(source, target)` pointers the decoder cannot see, such as handlers in a table
  of records. Each target is an entry.
- `names`: `{address: label}`. Every other address in the spans that something refers to is
  named by `labeler(address, kinds, code)`: `sub_XXXX` if called, `loc_XXXX` for other
  code, `dat_XXXX` for data.

A jump or return ends a path; a call, `SWI`, `WAI`, `SLP` and `STOP` continue. A path also
ends at an undefined opcode, `TEST` (`$00`, illegal outside test mode), eight `$FF` bytes
(erased memory), and where an instruction would run into data.

`linear(cpu, lo, hi, *, extents=(), names=None, labeler=default_labeler)` decodes one
instruction after another instead.

## `Listing`

| Field | Meaning |
| --- | --- |
| `insns` | `{pc: Step}`, ascending |
| `labels` | `{address: name}`, given and generated |
| `xrefs` | `{address: [Xref(pc, kind, addr)]}`, `kind` one of `call jump branch data table` |
| `unresolved` | indexed jumps and calls: `JMP`, `JSR` with no static target |
| `external` | `{address: why}` reached but not decoded: `outside data erased illegal cut` |
| `entries`, `extents`, `names`, `spans`, `cpu` | as given; `entries` with those from tables |

`rows(cuts=())` gives the spans as `Row(start, end, insn, extent)`, data cut at labels. An
instruction that starts inside another has a row of its own.

## Output

- `text(lst, *, comments=None, notes=None, blocks=None, pointers=None)`: the listing.
  `comments` `{address: text}` describe a label where it is defined and used, `notes` go on
  one row, `blocks` are lines above a row. A 16-bit immediate equal to a label's address is
  marked with it; `pointers` limits this to the addresses it holds.
- `equates(lst, addrs=None, comments=None)`: `NAME EQU $ADDR`, by default for the labels
  `text` has no row for.
- `xref_text(lst)`: `ADDR LABEL <- PC:OP, ...`.

`HC11.VECTORS` and `HD6303.VECTORS` name the interrupt vectors, `{address: source}`.

## Command line

`m68hc11 dis|xref IMAGE@BASE [--cpu hc11|hd6303] [--entry ADDR] [-D NAME=ADDR]
[--bytes|--words|--code|--string|--mixed LO:HI] [--no-vectors] [--linear LO:HI]`

Addresses are hexadecimal; a range is `LO:HI` or `LO+N`. An image that ends at `$FFFF` is
traced from its vector table.
