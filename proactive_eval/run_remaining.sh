#!/bin/bash
set -euo pipefail
ROOT=/home/coder/src/MMDuet2
EVAL="$ROOT/proactive_eval"
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$EVAL"
export PYTHONUNBUFFERED=1
export MAX_PIXELS=$((128*28*28))
export VIDEO_MAX_PIXELS=$MAX_PIXELS
cd "$EVAL"

run_inf() {
  local gpu="$1" split="$2" interval="$3" start="$4" end="$5" out="$6"
  echo "[$(date -Is)] GPU${gpu} START split=${split} idx=${start}:${end} -> ${out}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u inference.py \
    --output_dir "outputs/mmduet2/${split}" \
    --llm_pretrained /data/MMDuet2 \
    --attn_implementation sdpa \
    --frame_interval "$interval" \
    --test_fname "./data/annotations/${split}-frame_input_format.json" \
    --output_fname "$out" \
    --start_idx "$start" --end_idx "$end"
  echo "[$(date -Is)] GPU${gpu} DONE split=${split} idx=${start}:${end}"
}

gpu="${1:?gpu id}"
case "$gpu" in
  0)
    run_inf 0 tv 1.0 28 167 outputs/mmduet2/tv/pred.resume0.jsonl
    run_inf 0 ego 1.0 0 82 outputs/mmduet2/ego/pred.gpu0.jsonl
    ;;
  1)
    run_inf 1 tv 1.0 198 334 outputs/mmduet2/tv/pred.resume1.jsonl
    run_inf 1 ego 1.0 82 164 outputs/mmduet2/ego/pred.gpu1.jsonl
    ;;
  2)
    run_inf 2 vad 1.0 58 101 outputs/mmduet2/vad/pred.jsonl
    run_inf 2 ego 1.0 164 245 outputs/mmduet2/ego/pred.gpu2.jsonl
    ;;
  3)
    run_inf 3 ego 1.0 245 326 outputs/mmduet2/ego/pred.gpu3.jsonl
    ;;
  *)
    echo "unknown gpu $gpu" >&2
    exit 1
    ;;
esac
echo "[$(date -Is)] GPU${gpu} ALL JOBS COMPLETE"
