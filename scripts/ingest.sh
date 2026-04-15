#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "$(ls -A data/policies/*.pdf 2>/dev/null)" ]; then
  echo "No PDFs found in data/policies/. Generating synthetic ones..."
  python scripts/generate_policies.py
fi

python -m app.ingest "$@"
