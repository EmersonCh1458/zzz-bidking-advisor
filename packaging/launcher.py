"""PyInstaller entry point for ZZZ Bidking Advisor."""

import os
import sys


def _ensure_stdio() -> None:
    """PyInstaller --noconsole sets stdout/stderr to None; uvicorn needs valid streams."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _limit_openblas_threads() -> None:
    """Keep OpenBLAS from reserving one 32 MB buffer per logical CPU.

    Must run before numpy is imported; the packaged app only does small
    dot products, so a single worker is enough and saves hundreds of MB of
    committed memory.
    """
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


if __name__ == "__main__":
    _limit_openblas_threads()
    _ensure_stdio()
    from zzz_auction.cli import main

    main()
