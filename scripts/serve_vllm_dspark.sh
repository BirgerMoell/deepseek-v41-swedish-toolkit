#!/usr/bin/env bash
# Ready-to-run vLLM server for DeepSeek-V4.1-Flash-1214 (8x H200, TP=8)
# with native lossless DSpark speculative decoding (k=3) and DeepSeek R1 reasoning parser.
set -euo pipefail

MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

exec vllm serve "$MODEL" \
  --tensor-parallel-size 8 \
  --disable-custom-all-reduce \
  --trust-remote-code \
  --reasoning-parser deepseek_r1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3}' \
  --host "$HOST" \
  --port "$PORT"
