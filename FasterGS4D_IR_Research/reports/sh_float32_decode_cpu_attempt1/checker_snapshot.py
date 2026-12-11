"""Small CPU-only checker of the exact SH0 reference, run only after commit.

Uses stdlib only. The independent rounding oracle scales integer numerator and
denominator, then uses quotient/remainder and parity; it does not use the tested
library's candidate search or binary64 conversion. The optional-looking legacy
evidence is intentionally fixed: all 1889 saved mismatch records contain just
one distinct DC word, so this is an existing-artifact check, not broad GPU
coverage. No Torch/native import, new GPU call, STE, or production change occurs.

An external parent must record the actual process exit code and stdout/stderr.
This checker records its own PID/argv and result, never invents that receipt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
LIBRARY = ROOT / "prototypes/sh_float32_decode_reference.py"
LEGACY = ROOT / "reports/sh_guard_preprocess_clamp_diagnosis_attempt1/result.json"
LEGACY_SHA256 = "5538bc9eddbcd8a5a25e34456cdb6e84d095b22bfec4c5b0892707e7d15f2773"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def committed(path: Path) -> str:
    """Check tracked HEAD bytes after Git's configured clean conversion."""
    relative = path.relative_to(ROOT).as_posix()
    tracked = subprocess.check_output(
        ["git", "rev-parse", "HEAD:" + relative], cwd=ROOT, text=True).strip()
    working = subprocess.check_output(
        ["git", "hash-object", "--path=" + relative, str(path)], cwd=ROOT, text=True).strip()
    require(tracked == working, "Uncommitted source or evidence: " + relative)
    return tracked


def independent_round(value: Fraction) -> int:
    """Independent integer quotient/remainder implementation, bounded finite."""
    if value == 0:
        return 0
    negative = value < 0
    numerator, denominator = abs(value.numerator), value.denominator
    require(abs(value) <= Fraction((1 << 24) - 1) * (1 << 104), "oracle overflow")
    exponent = numerator.bit_length() - denominator.bit_length()
    below = (numerator < (denominator << exponent) if exponent >= 0
             else (numerator << -exponent) < denominator)
    if below:
        exponent -= 1
    shift = 149 if exponent < -126 else 23 - exponent
    scaled_n = numerator << max(shift, 0)
    scaled_d = denominator << max(-shift, 0)
    significand, remainder = divmod(scaled_n, scaled_d)
    if 2 * remainder > scaled_d or (2 * remainder == scaled_d and significand & 1):
        significand += 1
    if exponent < -126:
        word = significand  # Includes a carry to minimum normal, word 0x00800000.
    else:
        if significand == 1 << 24:
            significand >>= 1
            exponent += 1
        word = ((exponent + 127) << 23) | (significand - (1 << 23))
    require(0 <= word <= 0x7F7FFFFF, "oracle output outside finite range")
    return word | (0x80000000 if negative else 0)


def independent_value(word: int) -> Fraction:
    """All finite binary32 values are exactly representable as binary64."""
    value = struct.unpack(">f", struct.pack(">I", word))[0]
    return Fraction.from_float(value)


def check_equal(result: dict, name: str, actual, expected) -> None:
    row = {"name": name, "passed": actual == expected,
           "actual": actual, "expected": expected}
    result["checks"].append(row)
    require(row["passed"], name)


def expect_error(result: dict, name: str, function, argument, error_type) -> None:
    try:
        function(argument)
    except error_type:
        result["checks"].append({"name": name, "passed": True,
                                 "expected_exception": error_type.__name__})
    else:
        result["checks"].append({"name": name, "passed": False})
        raise AssertionError("Expected rejection: " + name)


def run_checks(reference, result: dict) -> None:
    check_equal(result, "C0_literal_bits",
                struct.unpack(">I", struct.pack(">f", 0.28209479177387814))[0], 0x3E906EBB)
    check_equal(result, "C0_exact_fraction", reference.C0_EXACT == Fraction(9465531, 1 << 25), True)
    check_equal(result, "C0_bits_exact_value",
                reference.float32_bits_to_fraction(reference.C0_BITS) == reference.C0_EXACT, True)
    check_equal(result, "half_bits_exact_value",
                reference.float32_bits_to_fraction(reference.HALF_BITS) == Fraction(1, 2), True)

    p = lambda exponent: Fraction(2) ** exponent
    cases = [
        ("zero", Fraction(0), 0),
        ("one", Fraction(1), 0x3F800000),
        ("negative_one", Fraction(-1), 0xBF800000),
        ("min_subnormal", p(-149), 1),
        ("max_subnormal", p(-126) - p(-149), 0x007FFFFF),
        ("min_normal", p(-126), 0x00800000),
        ("max_finite", Fraction((1 << 24) - 1) * p(104), 0x7F7FFFFF),
        ("halfway_one_lower_even", Fraction(1) + p(-24), 0x3F800000),
        ("halfway_one_upper_even", Fraction(1) + 3 * p(-24), 0x3F800002),
        ("halfway_underflow_even_zero", p(-150), 0),
        ("halfway_subnormal_upper_even", 3 * p(-150), 2),
        ("halfway_subnormal_to_normal", p(-126) - p(-150), 0x00800000),
        ("halfway_power_boundary", Fraction(1) - p(-25), 0x3F800000),
        ("above_midpoint_double_rounding", Fraction(1) + p(-24) + p(-80), 0x3F800001),
        ("below_midpoint_double_rounding", Fraction(1) + 3 * p(-24) - p(-80), 0x3F800001),
    ]
    # Mirror every nonzero rational, including zero-underflow cases.
    cases += [("negative_" + name, -value, bits | 0x80000000)
              for name, value, bits in list(cases) if value > 0]
    result["rational_case_count"] = len(cases)
    for name, value, bits in cases:
        check_equal(result, "round/" + name, reference.round_fraction_to_float32_bits(value), bits)
        check_equal(result, "integer_oracle/" + name, independent_round(value), bits)
    for name, value, naive_bits in (
        ("above", Fraction(1) + p(-24) + p(-80), 0x3F800000),
        ("below", Fraction(1) + 3 * p(-24) - p(-80), 0x3F800002),
    ):
        actual = struct.unpack(">I", struct.pack(">f", float(value)))[0]
        check_equal(result, "double_cast_counterexample/" + name, actual, naive_bits)
        check_equal(result, "double_cast_is_not_exact/" + name,
                    actual != reference.round_fraction_to_float32_bits(value), True)

    known_decode = {0x00000000: 0x3F000000, 0x80000000: 0x3F000000,
                    0x3F800000: 0x3F48375E, 0xBF800000: 0x3E5F228A,
                    0xBFE2DFC4: 0xB1FD6160}
    dc_words = list(known_decode) + [
        0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,
        0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF,
        0x3E800000, 0xBE800000, 0xBFE2DFC3, 0xBFE2DFC5,
    ]
    result["decode_case_count"] = len(dc_words)
    for word in dc_words:
        value = independent_value(word)
        check_equal(result, f"exact_input/0x{word:08x}",
                    reference.float32_bits_to_fraction(word) == value, True)
        exact = Fraction(1, 2) + Fraction(9465531, 1 << 25) * value
        check_equal(result, f"decode_exact/0x{word:08x}", reference.exact_decode(word) == exact, True)
        decoded = reference.decode_bits(word)
        check_equal(result, f"decode_integer_oracle/0x{word:08x}", decoded, independent_round(exact))
        if word in known_decode:
            check_equal(result, f"decode_known/0x{word:08x}", decoded, known_decode[word])

    for word in (0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, -1, 1 << 32):
        expect_error(result, f"reject_word/{word}", reference.decode_bits, word, ValueError)
    for value in (True, False, 1.0, "0x3f800000", None):
        expect_error(result, "reject_type/" + repr(value), reference.decode_bits, value, TypeError)
    expect_error(result, "reject_rounded_input", reference.round_fraction_to_float32_bits, 1.0, TypeError)
    expect_error(result, "reject_positive_overflow", reference.round_fraction_to_float32_bits,
                 reference.MAX_FINITE_EXACT + 1, ValueError)
    expect_error(result, "reject_negative_overflow", reference.round_fraction_to_float32_bits,
                 -reference.MAX_FINITE_EXACT - 1, ValueError)

    legacy = json.loads(LEGACY.read_text(encoding="utf-8"))
    require(legacy["schema"] == "sh_guard_preprocess.clamp_cpu_diagnosis.v1", "legacy schema")
    require(legacy["original_D_status"] == "failed and unchanged", "legacy failed status")
    rows = legacy["mismatch_details"]
    unique = {}
    mismatches = []
    for row in rows:
        dc_word = int(row["saved_DC"]["bits_hex"], 16)
        observed = int(row["colors"]["native_bridge_SH0"]["bits_hex"], 16)
        decoded = reference.decode_bits(dc_word)
        unique.setdefault(dc_word, set()).add(observed)
        if decoded != observed:
            mismatches.append({"primitive_id": row["primitive_id"], "channel": row["channel"],
                               "dc_bits": dc_word, "decoded_bits": decoded, "observed_bits": observed})
    result["legacy_saved_artifact_check"] = {
        "path": str(LEGACY), "sha256": LEGACY_SHA256,
        "records": len(rows), "distinct_DC_words": len(unique),
        "unique_pairs": [{"dc_bits": f"0x{word:08x}",
                          "observed_native_bits": [f"0x{v:08x}" for v in sorted(values)]}
                         for word, values in sorted(unique.items())],
        "mismatches": mismatches,
        "scope": "Existing saved mismatch rows only; no new GPU or all-input native proof",
        "original_D_remains_failed": True,
    }
    check_equal(result, "legacy_saved_records", len(rows), 1889)
    check_equal(result, "legacy_saved_distinct_DC_words", len(unique), 1)
    check_equal(result, "legacy_saved_decode_mismatches", len(mismatches), 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--library-sha256", required=True)
    parser.add_argument("--checker-sha256", required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / "reports"), "Output must be under this repository's reports")
    out.mkdir(parents=True, exist_ok=False)
    sources = {str(LIBRARY): args.library_sha256, str(SELF): args.checker_sha256,
               str(LEGACY): LEGACY_SHA256}
    result = {
        "schema": "sh_float32_decode_reference.cpu_result.v1", "pid": os.getpid(),
        "python": sys.executable, "argv": sys.argv, "cwd": str(Path.cwd()),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "complete": False, "all_passed": False, "checks": [],
        "source_sha256_expected": sources, "source_snapshots": [],
        "scope": "Pure-stdlib exact decode/rational checks and fixed saved JSON; no native or Torch",
        "original_D_status": "failed and unchanged",
    }
    exit_code = 1
    try:
        for source in (LIBRARY, SELF):
            snapshot = out / ("library_snapshot.py" if source == LIBRARY else "checker_snapshot.py")
            with snapshot.open("xb") as stream:
                stream.write(source.read_bytes())
            result["source_snapshots"].append({"source": str(source), "path": str(snapshot),
                                               "sha256": sha(snapshot)})
        result["source_sha256_before"] = {path: sha(Path(path)) for path in sources}
        require(result["source_sha256_before"] == sources, "Source/evidence SHA differs")
        result["committed_blobs"] = {path: committed(Path(path)) for path in sources}
        result["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        spec = importlib.util.spec_from_file_location("_exact_sh0_reference", LIBRARY)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        result["contract"] = reference.contract()
        run_checks(reference, result)
        result["complete"] = True
        result["all_passed"] = all(row["passed"] for row in result["checks"])
        exit_code = 0
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        result["source_sha256_after"] = {path: sha(Path(path)) if Path(path).is_file() else None
                                         for path in sources}
        result["sources_unchanged"] = result.get("source_sha256_before") == result["source_sha256_after"]
        result["torch_imported"] = "torch" in sys.modules
        result["numpy_imported"] = "numpy" in sys.modules
        result["native_backend_imported"] = any(name.startswith("FasterGS4DCudaBackend") for name in sys.modules)
        if not result["sources_unchanged"] or any(result[key] for key in (
                "torch_imported", "numpy_imported", "native_backend_imported")):
            result["complete"] = result["all_passed"] = False
            exit_code = 1
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        result["intended_exit_code"] = exit_code
        result_path = out / "result.json"
        write_json(result_path, result)
        print(json.dumps({"result_path": str(result_path), "result_sha256": sha(result_path),
                          "complete": result["complete"], "all_passed": result["all_passed"],
                          "checks": len(result["checks"]), "intended_exit_code": exit_code}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
