#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/DimABSA2026"
if [ ! -d "$DEST/.git" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/DimABSA/DimABSA2026.git "$DEST"
fi
cd "$DEST"
git sparse-checkout set task-dataset/track_a/subtask_1 evaluation_script sample_submission_files starter_kit || true
git checkout HEAD -- task-dataset/track_a/subtask_1 evaluation_script sample_submission_files starter_kit
echo "Data ready under $DEST"
