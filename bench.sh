#!/usr/bin/env bash
# Concurrent prefill→decode benchmark runner
# Usage:
#   ./bench.sh [-u URL] [-r RUNS] [-d DURATION] [-c CONCURRENCY] [-t TOKENS] [-p PROMPT_WORDS] [-w WARMUP] [-- csv jsonl outdir]
# Examples:
#   ./bench.sh -r 2000 -c 16 -t 64
#   ./bench.sh -d 300 -c 32 -t 128 -p 48
#   BASE=http://localhost:8000 ./bench.sh -r 1000
set -euo pipefail

# -------- defaults --------
BASE="${BASE:-http://127.0.0.1:8000}"
RUNS=""
DURATION=""
CONCURRENCY="${CONCURRENCY:-16}"
TOKENS="${TOKENS:-64}"
PROMPT_WORDS="${PROMPT_WORDS:-24}"
WARMUP="${WARMUP:-5}"
CSV="0"
JSONL="0"
OUTDIR=""

# -------- args --------
print_help () {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  -u URL           Base URL (default: \$BASE or ${BASE})
  -r RUNS          Total iterations (mutually exclusive with -d)
  -d DURATION      Duration in seconds (mutually exclusive with -r)
  -c CONCURRENCY   Parallel workers (default: ${CONCURRENCY})
  -t TOKENS        max_new_tokens per decode (default: ${TOKENS})
  -p WORDS         Prompt words (default: ${PROMPT_WORDS})
  -w WARMUP        Warmup iterations (default: ${WARMUP})
  --csv            Also write CSV
  --jsonl          Also write JSONL
  --outdir DIR     Output dir (default: logs_bench/<timestamp>)
  -h               Help

Env:
  BASE, CONCURRENCY, TOKENS, PROMPT_WORDS, WARMUP can override defaults.
EOF
}

# simple getopt
while (( "$#" )); do
  case "${1}" in
    -u) BASE="${2}"; shift 2;;
    -r) RUNS="${2}"; shift 2;;
    -d) DURATION="${2}"; shift 2;;
    -c) CONCURRENCY="${2}"; shift 2;;
    -t) TOKENS="${2}"; shift 2;;
    -p) PROMPT_WORDS="${2}"; shift 2;;
    -w) WARMUP="${2}"; shift 2;;
    --csv) CSV="1"; shift;;
    --jsonl) JSONL="1"; shift;;
    --outdir) OUTDIR="${2}"; shift 2;;
    -h|--help) print_help; exit 0;;
    *) echo "Unknown arg: $1"; print_help; exit 1;;
  esac
done

if [[ -n "${RUNS}" && -n "${DURATION}" ]]; then
  echo "Error: -r RUNS and -d DURATION are mutually exclusive." >&2
  exit 1
fi

# pick default outdir with timestamp if not provided
TS="$(date +'%Y%m%d-%H%M%S')"
OUTDIR="${OUTDIR:-logs_bench/${TS}}"

# -------- deps --------
command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
if ! python3 -c 'import requests' 2>/dev/null; then
  echo "python3 'requests' not installed. Try: pip install requests"
  exit 1
fi
mkdir -p "${OUTDIR}"

# -------- health check --------
echo "Waiting for service health at ${BASE}/healthz ..."
ATTEMPTS=60
for i in $(seq 1 ${ATTEMPTS}); do
  if curl -fsS "${BASE}/healthz" >/dev/null 2>&1; then
    echo "Service is healthy (attempt $i/${ATTEMPTS})."
    break
  fi
  if [[ "$i" -eq "${ATTEMPTS}" ]]; then
    echo "Service did not become healthy after ${ATTEMPTS} seconds." >&2
    exit 2
  fi
  sleep 1
done

# -------- run --------
echo "Running benchmark:"
echo "  url=${BASE}"
[[ -n "${RUNS}" ]] && echo "  runs=${RUNS}" || echo "  duration=${DURATION:-60}"
echo "  concurrency=${CONCURRENCY}"
echo "  max_new_tokens=${TOKENS}"
echo "  prompt_words=${PROMPT_WORDS}"
echo "  warmup=${WARMUP}"
echo "  outdir=${OUTDIR}"
EXTRA_FLAGS=()
[[ "${CSV}" == "1" ]] && EXTRA_FLAGS+=(--csv)
[[ "${JSONL}" == "1" ]] && EXTRA_FLAGS+=(--jsonl)

# choose target: runs or duration
if [[ -n "${RUNS}" ]]; then
  python3 bench.py \
    --url "${BASE}" \
    --runs "${RUNS}" \
    --concurrency "${CONCURRENCY}" \
    --new_tokens "${TOKENS}" \
    --prompt_words "${PROMPT_WORDS}" \
    --warmup "${WARMUP}" \
    --outdir "${OUTDIR}" \
    "${EXTRA_FLAGS[@]}"
else
  DURATION="${DURATION:-60}"
  python3 bench.py \
    --url "${BASE}" \
    --duration "${DURATION}" \
    --concurrency "${CONCURRENCY}" \
    --new_tokens "${TOKENS}" \
    --prompt_words "${PROMPT_WORDS}" \
    --warmup "${WARMUP}" \
    --outdir "${OUTDIR}" \
    "${EXTRA_FLAGS[@]}"
fi

# -------- summary --------
SUMMARY="${OUTDIR}/bench_summary.txt"
JSON_SUM="${OUTDIR}/bench_summary.json"
if [[ -f "${SUMMARY}" ]]; then
  echo
  echo "=== Summary (${SUMMARY}) ==="
  cat "${SUMMARY}"
else
  echo "Summary not found at ${SUMMARY} (benchmark may have failed)." >&2
fi

echo
echo "Artifacts:"
echo "  ${JSON_SUM}"
echo "  ${SUMMARY}"
echo "  ${OUTDIR}/bench_results.json"
[[ "${CSV}" == "1" ]] && echo "  ${OUTDIR}/bench_results.csv"
[[ "${JSONL}" == "1" ]] && echo "  ${OUTDIR}/bench_results.jsonl"
