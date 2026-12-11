"""PyInstaller entry point for ZZZ Bidking Advisor."""

import os
import sys


def _ensure_stdio() -> None:
    """PyInstaller --noconsole sets stdout/stderr to None; uvicorn needs valid streams."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


if __name__ == "__main__":
    _ensure_stdio()
    from zzz_auction.cli import main

    main()
