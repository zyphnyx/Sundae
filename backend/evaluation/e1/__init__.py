"""E1 external-evaluator calibration utilities.

The package consumes frozen evaluation artifacts only.  It is intentionally
separate from production execution and the deterministic Sundae evaluator.
"""

from .foundation import (
    BASELINE_RELATIVE_PATH,
    EXPECTED_HASHES,
    build_calibration_subset,
    build_eligibility_matrix,
    build_interchange,
    load_frozen_inputs,
    verify_frozen_inputs,
)

__all__ = [
    "BASELINE_RELATIVE_PATH",
    "EXPECTED_HASHES",
    "build_calibration_subset",
    "build_eligibility_matrix",
    "build_interchange",
    "load_frozen_inputs",
    "verify_frozen_inputs",
]
