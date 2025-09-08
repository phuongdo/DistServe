BASE="http://localhost:8000"

# Prefill
PREFILL=$(curl -s -X POST "$BASE/prefill" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello world"}')

echo "$PREFILL" | jq .

# Extract values
PKV_KEY=$(jq -r '.pkv_key' <<<"$PREFILL")
LAST=$(jq -r '.last_token_id' <<<"$PREFILL")

# Decode
DECODE=$(curl -s -X POST "$BASE/decode" \
  -H "Content-Type: application/json" \
  -d "$(jq -n --arg pkv_key "$PKV_KEY" --argjson last "$LAST" \
        '{pkv_key:$pkv_key, last_token_id:$last, max_new_tokens:16}')")

echo "$DECODE" | jq .
