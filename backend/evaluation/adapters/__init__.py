"""Optional external evaluation adapters.

Importing this package never imports DeepEval, RAGChecker, Ragas, or
docling-eval.  Each adapter performs its own lazy availability check.
"""

from .base import AdapterStatus, AdapterResult
from .deepeval import DeepEvalAdapter
from .docling_eval import DoclingEvalAdapter
from .ragas import RagasAdapter
from .ragchecker import RAGCheckerAdapter

__all__ = [
    "AdapterResult",
    "AdapterStatus",
    "DeepEvalAdapter",
    "DoclingEvalAdapter",
    "RAGCheckerAdapter",
    "RagasAdapter",
]
