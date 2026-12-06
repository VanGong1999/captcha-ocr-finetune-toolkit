#!/bin/sh
set -eu
invoice_launcher_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${INVOICE_VERIFIER_PYTHON:-}" ]; then
  exec "$INVOICE_VERIFIER_PYTHON" "$invoice_launcher_dir/launcher.py" "$@"
elif [ -x "$invoice_launcher_dir/../.venv-mps-full-data/bin/python" ]; then
  exec "$invoice_launcher_dir/../.venv-mps-full-data/bin/python" "$invoice_launcher_dir/launcher.py" "$@"
elif [ -x "$invoice_launcher_dir/../../.venv/bin/python" ]; then
  exec "$invoice_launcher_dir/../../.venv/bin/python" "$invoice_launcher_dir/launcher.py" "$@"
elif [ -x "$invoice_launcher_dir/../../.venv-mps/bin/python" ]; then
  exec "$invoice_launcher_dir/../../.venv-mps/bin/python" "$invoice_launcher_dir/launcher.py" "$@"
else
  exec python3 "$invoice_launcher_dir/launcher.py" "$@"
fi
