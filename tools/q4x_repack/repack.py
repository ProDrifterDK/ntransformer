#!/usr/bin/env python3
"""Entry point for the Qwen4 repack tool. See q4x_repack/cli.py and README.md."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from q4x_repack import cli  # noqa: E402

if __name__ == "__main__":
    sys.exit(cli.main())
