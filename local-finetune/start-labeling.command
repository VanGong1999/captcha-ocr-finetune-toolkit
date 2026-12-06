#!/bin/zsh
set -euo pipefail
umask 077
# Portable public template; configure paths explicitly, keep private fixtures local.
task_project="${OCR_PROJECT_ROOT:?Set the local-finetune directory}"
task_python="${OCR_PYTHON:?Set the Python executable}"
task_data="${OCR_DATA:?Set the annotation data directory}"
task_dictionary="${OCR_DICTIONARY:?Set the dictionary file}"
if curl --noproxy '*' --max-time 2 --fail --silent http://127.0.0.1:8766/data > /dev/null; then
  open 'http://127.0.0.1:8766'
  exit 0
fi
exec "$task_python" "$task_project/scripts/annotate.py" --data "$task_data" --dict "$task_dictionary" --open "$@"
