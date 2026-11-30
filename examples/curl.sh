#!/usr/bin/env bash
# API recipes for a running nanoinfer server.
#
#   nanoinfer serve --model-dir models/smollm2-135m &
#   ./examples/curl.sh
#
# Every request below is plain OpenAI wire format, so the same bodies work against
# any OpenAI-compatible endpoint by changing BASE_URL.

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:-smollm2-135m}"

echo "== health =="
curl -s "$BASE_URL/healthz" | python -m json.tool

echo
echo "== models =="
curl -s "$BASE_URL/v1/models" | python -m json.tool

echo
echo "== chat completion (non-streaming) =="
curl -s "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is paged attention? Answer in one sentence.\"}],
    \"max_tokens\": 64,
    \"temperature\": 0
  }" | python -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"]); print("\nusage:", d["usage"])'

echo
echo "== chat completion (streaming: raw SSE frames) =="
curl -sN "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Count from one to five.\"}],
    \"max_tokens\": 40,
    \"temperature\": 0,
    \"stream\": true
  }" | head -n 6

echo
echo "== gated/adhoc stop sequence =="
curl -s "$BASE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Write two sentences about batching.\"}],
    \"max_tokens\": 80,
    \"stop\": [\".\"]
  }" | python -c 'import json,sys; d=json.load(sys.stdin); c=d["choices"][0]; print(repr(c["message"]["content"])); print("finish_reason:", c["finish_reason"])'

echo
echo "== KV cache / scheduler state =="
curl -s "$BASE_URL/stats" | python -m json.tool

echo
echo "== Prometheus metrics (selected) =="
curl -s "$BASE_URL/metrics" | grep -E '^nanoinfer_(requests_total|generation_tokens_total|ttft_seconds_count|kv_cache_usage_ratio)' || true
