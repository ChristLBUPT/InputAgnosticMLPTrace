
#!/usr/bin/env bash

set -euo pipefail

MODE="${1:-}"

PYTHON_BIN="python"
SCRIPT_PATH="ioi_task.py"

# Edit these hard-coded commands directly when you want to change defaults.
MAIN_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" main
  --dataset-type ioi
  --device cuda:0
)

PATCH_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" patch
  --dataset-type ioi
  --device cuda:0
  --seed 114
  --neuronset-file-name ../mechanism_results/neurons/empirical/neurons_S2_200-balanced.json
)

NEURON_TOPK_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" neuron_topk
  --dataset-type ioi
  --device cuda:0
  --topk-per-sample 10
  --global-topk 200
  --balanced-neuron-topk
)

PATH_PATCHING_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" path_patching
  --dataset-type ioi
  --device cuda:0
  --path-patching-samples 16
  --path-patching-heads-file ./ioi_attn_out/heads_for_path_patching_ioi_attn.json
  --path-patching-neuron-topk 800
  --path-patching-subset-k 200
  --path-patching-mc-samples 32
)

ATTENTION_ATTRIBUTION_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" attention_attribution
  --dataset-type ioi
  --device cuda:0
  --attention-attribution-topk 100
  --attention-attribution-samples -1
)

ATTENTION_MLP_ATTRIBUTION_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" attention_mlp_attribution
  --dataset-type ioi
  --device cuda:0
  --attention-mlp-heads-file ./ioi_attn_out/heads_for_path_patching_ioi_attn.json
  --attention-mlp-topk 200
  --attention-mlp-samples -1
)

PROBELESS_CMD=(
  "$PYTHON_BIN" "$SCRIPT_PATH" probeless
  --probeless-heads-file ./ioi_attn_out/heads_for_path_patching_ioi_attn.json
  --dataset-type ioi
  --device cuda:0
  --probeless-topk 200
  --probeless-samples -1
)

usage() {
  cat <<'EOF'
Usage: ./ioi_task.sh <mode>

Modes:
  main
  patch
  neuron_topk
  path_patching
  attention_attribution
  attention_mlp_attribution
  probeless
EOF
}

if [[ -z "$MODE" ]]; then
  usage
  exit 1
fi

shift

case "$MODE" in
  main)
    "${MAIN_CMD[@]}" "$@"
    ;;
  patch)
    "${PATCH_CMD[@]}" "$@"
    ;;
  neuron_topk)
    "${NEURON_TOPK_CMD[@]}" "$@"
    ;;
  path_patching)
    "${PATH_PATCHING_CMD[@]}" "$@"
    ;;
  attention_attribution)
    "${ATTENTION_ATTRIBUTION_CMD[@]}" "$@"
    ;;
  attention_mlp_attribution)
    "${ATTENTION_MLP_ATTRIBUTION_CMD[@]}" "$@"
    ;;
  probeless)
    "${PROBELESS_CMD[@]}" "$@"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 1
    ;;
esac
