#!/usr/bin/env bash
# Hard eval (thinking mode) with an SGLang server in the lmsysorg/sglang image. args: OUT TAG MODEL_PATH [server args...]
set -euo pipefail
OUT=$1; TAG=$2; MODEL=$3; shift 3
export HF_HUB_OFFLINE=1
python3 -m sglang.launch_server --model-path $MODEL --host 127.0.0.1 --port 30000 --context-length ${CTX_LEN:-32768} \
    --mem-fraction-static 0.85 --max-running-requests 256 --reasoning-parser qwen3 "$@" > $OUT/server_$TAG.log 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:30000/health > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -30 $OUT/server_$TAG.log; exit 1; }
  sleep 10
done
# HARD_TASKS: comma list of name:samples:max_tokens (default: the full set, AIME x4)
TASKS=""
for t in $(echo ${HARD_TASKS:-math500:1:16384,gpqa:1:16384,aime:4:28672} | tr , ' '); do TASKS="$TASKS --task $t"; done
python3 hard/client.py --url http://127.0.0.1:30000 --out $OUT/$TAG.jsonl $TASKS
kill $SERVER || true
