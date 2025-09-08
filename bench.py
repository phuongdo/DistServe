#!/usr/bin/env python3
import argparse, time, json, random, pathlib, statistics, threading, queue, csv
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# -------------------- Prompt --------------------
WORDS = [
    "sunrise","mountain","river","forest","city","ocean","sky","cloud",
    "bird","light","shadow","breeze","valley","peak","horizon","path",
    "stone","bridge","autumn","dawn","harbor","storm","echo","ember"
]

def rand_prompt(n=16, rng: Optional[random.Random]=None):
    R = rng or random
    return " ".join(R.choice(WORDS) for _ in range(n))

# -------------------- HTTP ----------------------
def make_session(pool_size: int, timeout: float, retries: int, backoff: float) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"GET", "POST"},
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=pool_size)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.request_timeout = timeout
    return s

# -------------------- Metrics -------------------
@dataclass
class IterMetrics:
    iter: int
    prefill_s: float
    decode_s: float
    new_tokens: int
    tokens_per_sec: float
    status: str = "ok"
    error: Optional[str] = None

@dataclass
class AggStats:
    count: int
    avg: float
    p50: float
    p90: float
    p99: float
    stdev: float

def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    vs = sorted(values)
    idx = min(len(vs)-1, max(0, int(round((p/100.0)*(len(vs)-1)))))
    return vs[idx]

def summarize(values: List[float]) -> AggStats:
    if not values:
        return AggStats(0,0,0,0,0,0)
    return AggStats(
        count=len(values),
        avg=statistics.mean(values),
        p50=percentile(values, 50),
        p90=percentile(values, 90),
        p99=percentile(values, 99),
        stdev=statistics.pstdev(values) if len(values)>1 else 0.0
    )

# -------------------- Worker --------------------
@dataclass
class Job:
    idx: int
    prompt: str

@dataclass
class WorkerResult:
    iters: List[IterMetrics] = field(default_factory=list)

def do_one(base: str, session: requests.Session, prompt: str, new_tokens: int, timeout: float) -> IterMetrics:
    t0 = time.perf_counter()
    r = session.post(f"{base}/prefill", json={"prompt": prompt}, timeout=timeout)
    if r.status_code >= 400:
        return IterMetrics(-1, 0, 0, 0, 0, status="prefill_http_err", error=f"{r.status_code} {r.text[:200]}")
    try:
        pre = r.json()
    except Exception as e:
        return IterMetrics(-1, 0, 0, 0, 0, status="prefill_json_err", error=str(e))
    t1 = time.perf_counter()

    r2 = session.post(f"{base}/decode", json={
        "pkv_key": pre["pkv_key"],
        "last_token_id": pre["last_token_id"],
        "max_new_tokens": new_tokens
    }, timeout=timeout)
    if r2.status_code >= 400:
        return IterMetrics(-1, t1-t0, 0, 0, 0, status="decode_http_err", error=f"{r2.status_code} {r2.text[:200]}")
    try:
        dec = r2.json()
    except Exception as e:
        return IterMetrics(-1, t1-t0, 0, 0, 0, status="decode_json_err", error=str(e))
    t2 = time.perf_counter()

    prefill_time = t1 - t0
    decode_time = t2 - t1
    out_ids = dec.get("output_ids", [])
    new_tok = max(0, len(out_ids) - 1)
    tps = (new_tok / decode_time) if decode_time > 0 else 0.0

    return IterMetrics(-1, prefill_time, decode_time, new_tok, tps, status="ok")

def worker_loop(
    wid: int,
    base: str,
    session: requests.Session,
    jobs: "queue.Queue[Job]",
    results: "queue.Queue[IterMetrics]",
    new_tokens: int,
    timeout: float,
    stop_event: threading.Event
):
    while not stop_event.is_set():
        try:
            job = jobs.get(timeout=0.1)
        except queue.Empty:
            if stop_event.is_set():
                break
            continue
        try:
            m = do_one(base, session, job.prompt, new_tokens, timeout)
            m.iter = job.idx
            results.put(m)
        finally:
            jobs.task_done()

# -------------------- Runner --------------------
def main():
    ap = argparse.ArgumentParser(description="Concurrent benchmark for prefill+decode")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL")
    ap.add_argument("--runs", type=int, default=0, help="Total iterations (0 => use duration)")
    ap.add_argument("--duration", type=float, default=60.0, help="Benchmark duration in seconds (used if runs==0)")
    ap.add_argument("--concurrency", type=int, default=8, help="Parallel workers")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup iterations (serial)")
    ap.add_argument("--new_tokens", type=int, default=64, help="max_new_tokens per decode")
    ap.add_argument("--prompt_words", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout seconds")
    ap.add_argument("--pool", type=int, default=128, help="HTTP connection pool size")
    ap.add_argument("--retries", type=int, default=3, help="HTTP retries for 5xx/429")
    ap.add_argument("--backoff", type=float, default=0.2, help="Retry backoff factor")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--max_queue", type=int, default=0, help="Max in-flight queue (0 = unbounded)")
    ap.add_argument("--outdir", default="logs_bench", help="Output directory")
    ap.add_argument("--csv", action="store_true", help="Also write CSV of iterations")
    ap.add_argument("--jsonl", action="store_true", help="Also write JSONL of iterations")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base = args.url.rstrip("/")
    outdir = pathlib.Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    # Warmup (serial)
    warm_session = make_session(pool_size=max(args.pool, args.concurrency), timeout=args.timeout, retries=args.retries, backoff=args.backoff)
    print(f"Warmup: {args.warmup} iterations …")
    for i in range(args.warmup):
        pmpt = rand_prompt(args.prompt_words, rng)
        m = do_one(base, warm_session, pmpt, args.new_tokens, args.timeout)
        print(f"  warmup[{i+1}/{args.warmup}] status={m.status} prefill={m.prefill_s:.3f}s decode={m.decode_s:.3f}s tok/s={m.tokens_per_sec:.2f}")

    # Main session(s)
    session = make_session(pool_size=max(args.pool, args.concurrency*2), timeout=args.timeout, retries=args.retries, backoff=args.backoff)

    # Work queues
    max_q = args.max_queue if args.max_queue > 0 else 10_000_000
    jobs: "queue.Queue[Job]" = queue.Queue(maxsize=max_q)
    results: "queue.Queue[IterMetrics]" = queue.Queue()

    # Worker threads
    stop_event = threading.Event()
    threads = []
    for w in range(args.concurrency):
        t = threading.Thread(target=worker_loop, args=(w, base, session, jobs, results, args.new_tokens, args.timeout, stop_event), daemon=True)
        t.start()
        threads.append(t)

    # Producer
    iters_total = 0
    start = time.time()
    end_time = start + args.duration if args.runs == 0 else float("inf")
    target_runs = args.runs if args.runs > 0 else float("inf")

    def still_running() -> bool:
        if args.runs > 0:
            return iters_total < target_runs
        return time.time() < end_time

    try:
        while still_running():
            iters_total += 1
            jobs.put(Job(idx=iters_total, prompt=rand_prompt(args.prompt_words, rng)))
    except KeyboardInterrupt:
        print("Interrupted; draining …")

    # Close input and wait
    jobs.join()
    stop_event.set()
    for t in threads:
        t.join(timeout=1.0)

    # Drain results
    iters: List[IterMetrics] = []
    while True:
        try:
            iters.append(results.get_nowait())
        except queue.Empty:
            break

    # Stats
    oks = [m for m in iters if m.status == "ok"]
    errs = [m for m in iters if m.status != "ok"]
    prefill_lat = [m.prefill_s for m in oks]
    decode_lat = [m.decode_s for m in oks]
    tokens = [m.new_tokens for m in oks]
    tps_list = [m.tokens_per_sec for m in oks]

    total_new_tokens = sum(tokens)
    total_decode_time = sum(decode_lat)
    throughput = (total_new_tokens / total_decode_time) if total_decode_time > 0 else 0.0

    prefill_stats = summarize(prefill_lat)
    decode_stats = summarize(decode_lat)
    tps_stats = summarize(tps_list)

    summary = {
        "url": base,
        "concurrency": args.concurrency,
        "runs_requested": args.runs,
        "duration_s_requested": args.duration,
        "executed_iters": len(iters),
        "ok_iters": len(oks),
        "error_iters": len(errs),
        "new_tokens_per_decode": args.new_tokens,
        "prompt_words": args.prompt_words,
        "prefill_avg_s": round(prefill_stats.avg, 6),
        "prefill_p50_s": round(prefill_stats.p50, 6),
        "prefill_p90_s": round(prefill_stats.p90, 6),
        "prefill_p99_s": round(prefill_stats.p99, 6),
        "decode_avg_s": round(decode_stats.avg, 6),
        "decode_p50_s": round(decode_stats.p50, 6),
        "decode_p90_s": round(decode_stats.p90, 6),
        "decode_p99_s": round(decode_stats.p99, 6),
        "tokens_total": int(total_new_tokens),
        "throughput_tokens_per_sec": round(throughput, 4),
        "tokps_avg": round(tps_stats.avg, 4),
        "tokps_p50": round(tps_stats.p50, 4),
        "tokps_p90": round(tps_stats.p90, 4),
        "tokps_p99": round(tps_stats.p99, 4),
    }

    # Write outputs
    (outdir / "bench_summary.json").write_text(json.dumps(summary, indent=2))
    (outdir / "bench_summary.txt").write_text("\n".join(f"{k}: {v}" for k,v in summary.items()))

    # Detailed rows
    rows = [asdict(m) for m in iters]
    (outdir / "bench_results.json").write_text(json.dumps(rows, indent=2))
    if args.csv:
        with open(outdir / "bench_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["iter","prefill_s","decode_s","new_tokens","tokens_per_sec","status","error"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
    if args.jsonl:
        with open(outdir / "bench_results.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    # Console summary
    print("\n=== Summary ===")
    for k,v in summary.items():
        print(f"{k}: {v}")
    if errs:
        print(f"\nErrors: {len(errs)} (showing up to 5)")
        for e in errs[:5]:
            print(f"  iter={e.iter} status={e.status} err={e.error}")

# python bench.py --duration 120 --concurrency 48 --pool 256 --timeout 40 --csv --jsonl
if __name__ == "__main__":
    main()
