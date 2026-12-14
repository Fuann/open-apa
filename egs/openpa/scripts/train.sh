#!/usr/bin/env bash
set -euo pipefail

# Reproduce the released OpenPA training configuration from scratch.
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
. "$repo_dir/path.sh"

exec bash scripts/train_pipeline.sh --stage 0 \
    --base-model openai/whisper-medium \
    --exp-dir exp/openpa \
    --word-representation score-token \
    --mixed-transcript-training true \
    --adaptive-substitution-loss true \
    --utterance-context-layer true \
    --utterance-pooling aspect-attention \
    --metric-for-best-model train_apa_macro_pcc \
    --per-device-train-batch-size 64 \
    --per-device-eval-batch-size 64 \
    --learning-rate 8e-4 \
    --num-train-epochs 5 \
    --warmup-steps 50 \
    --eval-steps 100 \
    --save-steps 100 \
    --test-sets speechocean762,multipa \
    "$@"
