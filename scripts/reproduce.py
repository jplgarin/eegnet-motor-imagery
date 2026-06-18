#!/usr/bin/env python
"""Thin entry point so the benchmark can be run as ``python scripts/reproduce.py``."""

from __future__ import annotations

from eegnet_mi.reproduce import main

if __name__ == "__main__":
    raise SystemExit(main())
