#!/bin/zsh
set -euo pipefail
umask 077
# Portable public template; configure paths explicitly, keep private fixtures local.
task_project="${OCR_PROJECT_ROOT:?Set the local-finetune directory}"
task_python="${OCR_PYTHON:?Set the Python executable}"
task_fixture="${OCR_PRIVATE_FIXTURE:?Set your private fixture JSON path; never commit it}"
task_out="${OCR_COLLECTION_OUT:?Set a new collection output directory}"
task_annotation="${OCR_ANNOTATION_DATA:?Set the annotation data directory}"
task_log="${OCR_COLLECTION_LOG:?Set the collection log path}"
mkdir -p "${task_log:h}"
"$task_python" "$task_project/scripts/collect_overnight.py" --fixture-config "$task_fixture" --out "$task_out" --annotation-data "$task_annotation" --until 08:00 --min-interval 30 --max-interval 30 --max-requests 10000 --prefill --collect "$@" 2>&1 | tee "$task_log"
