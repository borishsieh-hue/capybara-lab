"""Compatibility entry point. Use scripts/pilot.sh or capylab pilot."""

import sys

from capylab.cli import app

if __name__ == "__main__":
    app(args=["pilot", *sys.argv[1:]])
