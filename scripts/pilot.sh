#!/usr/bin/env bash
# Fixed-task baseline. CLI guards apply to both fresh and resumed runs.
set -euo pipefail
exec python -m capylab.cli pilot "$@"
