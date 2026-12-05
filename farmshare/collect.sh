#!/bin/bash
# Export completed extension targets, including costs from merged ledgers.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python "$ROOT/farmshare/collect.py" "$@"
