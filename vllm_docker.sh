#!/usr/bin/env bash
# 启动 vLLM（Qwen3-VL）示例；已相对「拉满」配置压低了 max_model_len 与每轮图片数以省显存。
# 先：docker stop vllm-qwen3-vl-30b 2>/dev/null; docker rm vllm-qwen3-vl-30b 2>/dev/null
# 路径、GPU、端口请按你的机器修改。

set -euo pipefail

docker run -d --name vllm-qwen3-vl-30b \
  --gpus '"device=5,6"' \
  -p 5016:8000 \
  -v /data/public/models/Qwen3-VL-30B-A3B-Thinking:/models \
  -v /data/vllm_cache:/root/.cache/huggingface \
  --ipc=host \
  vllm/vllm-openai:v0.13.0 \
  /models \
  --served-model-name qwen3-vl-30b \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 4}' \
  --mm-processor-cache-type lru \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml
