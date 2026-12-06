#!/bin/sh
invoice_launcher_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$invoice_launcher_dir/run.sh" "$@"
