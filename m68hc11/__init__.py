"""Instruction-level emulator and disassembler for the Motorola 68HC11 and Hitachi
HD6301/HD6303.

:class:`HC11` and :class:`HD6303` execute machine code and report registers,
memory and elapsed bus cycles; :func:`descend` disassembles a loaded image.  See
``README.md``.
"""

from .cpu import HC11, HD6303, HC11Error, IllegalOpcode, State, Step
from .listing import Extent, Listing, Xref, descend, equates, linear, text, xref_text
from .ops import (
    CC_C,
    CC_H,
    CC_I,
    CC_N,
    CC_S,
    CC_V,
    CC_X,
    CC_Z,
    PAGE1,
    PAGE1_6303,
    PAGE2,
    PAGE3,
    PAGE4,
)

__version__ = "0.3.0"
__all__ = [
    "HC11",
    "HD6303",
    "Step",
    "State",
    "IllegalOpcode",
    "HC11Error",
    "CC_S",
    "CC_X",
    "CC_H",
    "CC_I",
    "CC_N",
    "CC_Z",
    "CC_V",
    "CC_C",
    "PAGE1",
    "PAGE1_6303",
    "PAGE2",
    "PAGE3",
    "PAGE4",
    "Extent",
    "Listing",
    "Xref",
    "descend",
    "equates",
    "linear",
    "text",
    "xref_text",
    "__version__",
]
