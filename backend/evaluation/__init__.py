"""Sundae's framework-neutral evaluation foundation.

The package is intentionally outside ``app``.  Production code does not import
this package, and optional evaluator packages are imported only by adapters at
execution time.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
