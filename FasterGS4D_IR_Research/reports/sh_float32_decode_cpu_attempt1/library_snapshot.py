"""Exact binary32 reference for the single-rounded SH0 decode .5f + C0f * DCf.

The input and output APIs use IEEE 754 binary32 words, not Python floats. C0 is
the binary32 value of native sh_utils.cuh's 0.28209479177387814f literal. The
product and addition are evaluated as exact Fractions, followed by one binary32
round-to-nearest, ties-to-even operation. Subnormals are retained, not flushed.

This is a mathematical fused-decode reference, not proof of native compilation
semantics: the native source uses an ordinary inline expression, not an explicit
__fmaf_rn, and its build enables -use_fast_math. It is not an oracle for full SH4,
rasterization, gradients, or any straight-through estimator. Native agreement
must be checked independently against actual saved binary results.

Binary64 is used only to locate three adjacent binary32 candidates. Exact
Fraction comparisons verify that they bracket the input and determine the
nearest candidate, including ties. A binary64-then-binary32 cast alone can double
round; it is deliberately not used as the answer.
"""
from __future__ import annotations

from fractions import Fraction
import struct

C0_BITS = 0x3E906EBB
HALF_BITS = 0x3F000000
MAX_FINITE_BITS = 0x7F7FFFFF
SIGN_BIT = 0x80000000
C0_EXACT = Fraction(9465531, 33554432)
HALF_EXACT = Fraction(1, 2)
MAX_FINITE_EXACT = Fraction((1 << 24) - 1) * (1 << 104)


def _finite_word(bits: int) -> int:
    if type(bits) is not int:
        raise TypeError("binary32 word must be an int, excluding bool")
    if not 0 <= bits <= 0xFFFFFFFF:
        raise ValueError("binary32 word is outside uint32")
    if ((bits >> 23) & 0xFF) == 0xFF:
        raise ValueError("only finite binary32 words are supported")
    return bits


def float32_bits_to_fraction(bits: int) -> Fraction:
    """Return the exact real value of a finite binary32 word (both zeros -> 0)."""
    bits = _finite_word(bits)
    exponent = (bits >> 23) & 0xFF
    significand = bits & 0x7FFFFF
    if exponent:
        significand |= 1 << 23
        power = exponent - 150
    else:
        power = -149
    value = (Fraction(significand << power) if power >= 0
             else Fraction(significand, 1 << -power))
    return -value if bits & SIGN_BIT else value


def float32_bits_to_float(bits: int) -> float:
    """Display helper only; preserves signed zero. No rounding decision uses it."""
    return struct.unpack(">f", struct.pack(">I", _finite_word(bits)))[0]


def round_fraction_to_float32_bits(value: Fraction) -> int:
    """RN-even within [-max_finite, max_finite], retaining subnormals.

    Exact rational zero has no sign and is explicitly returned as +0. A negative
    nonzero rational that underflows to zero returns -0. Values outside this
    bounded scope are rejected, even if some would round to a finite endpoint.
    """
    if not isinstance(value, Fraction):
        raise TypeError("rounding input must be an exact Fraction")
    if value == 0:
        return 0
    magnitude = abs(value)
    if magnitude > MAX_FINITE_EXACT:
        raise ValueError("reference scope excludes values beyond max finite")

    # The approximate cast only identifies a local neighbourhood. The final
    # answer below is chosen by exact rational distances, never by this cast.
    approximate = float(magnitude)
    seed = struct.unpack(">I", struct.pack(">f", approximate))[0]
    lower = max(0, seed - 1)
    upper = min(MAX_FINITE_BITS, seed + 1)
    candidates = [(word, float32_bits_to_fraction(word))
                  for word in range(lower, upper + 1)]
    if not candidates or not candidates[0][1] <= magnitude <= candidates[-1][1]:
        raise ArithmeticError("binary64 localization failed exact bracketing")
    # Adjacent positive words are ordered by value. At a halfway tie the low
    # bit of the significand (also of the word) selects the even endpoint.
    word, _ = min(candidates, key=lambda pair: (abs(pair[1] - magnitude), pair[0] & 1))
    return word | (SIGN_BIT if value < 0 else 0)


def exact_decode(dc_bits: int) -> Fraction:
    """Exact real .5f + C0f * DCf, before the single final binary32 rounding."""
    return HALF_EXACT + C0_EXACT * float32_bits_to_fraction(dc_bits)


def decode_bits(dc_bits: int) -> int:
    """Decode finite binary32 DC to the exactly single-rounded binary32 word."""
    # C0 is positive and less than one; finite DC therefore cannot overflow the
    # bounded rounding domain, including the addition of the exact half.
    return round_fraction_to_float32_bits(exact_decode(dc_bits))


def contract() -> dict:
    """Serializable mathematical scope and fixed source-literal bit patterns."""
    return {
        "schema": "sh_float32_decode_reference.contract.v1",
        "expression": "RN_binary32_ties_even(Fraction(.5f) + Fraction(C0f) * Fraction(DCf))",
        "C0_source_literal": "0.28209479177387814f",
        "C0_bits": f"0x{C0_BITS:08x}",
        "C0_exact": [C0_EXACT.numerator, C0_EXACT.denominator],
        "half_bits": f"0x{HALF_BITS:08x}",
        "max_finite_bits": f"0x{MAX_FINITE_BITS:08x}",
        "input": "all finite IEEE binary32 words; NaN/Inf and bool rejected",
        "rounding": "round to nearest, ties to even; retain subnormals",
        "exact_zero": "+0; negative nonzero values rounding to zero retain -0",
        "binary64_role": "candidate localization only; exact bracketing and Fraction distance decide",
        "native_compilation_semantics_proven": False,
        "full_SH4_or_gradient_oracle": False,
    }
