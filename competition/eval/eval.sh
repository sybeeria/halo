#!/usr/bin/env bash
set -euo pipefail
exec "${CAD_EVAL_PYTHON:-python3}" "$(dirname -- "${BASH_SOURCE[0]}")/cad_eval.py" "$@"
