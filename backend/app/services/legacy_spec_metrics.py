"""Process-local counters for legacy reconstruction; no source or query data."""
from collections import Counter
from threading import Lock

_counts: Counter[str] = Counter()
_lock = Lock()


def record_legacy_spec_reconstruction(kind: str) -> None:
    if kind not in {"answer_spec", "record_spec", "evidence_slot_plan"}:
        raise ValueError("unknown reconstruction counter")
    with _lock:
        _counts[kind] += 1


def legacy_spec_reconstruction_counts() -> dict[str, int]:
    with _lock:
        return dict(_counts)
