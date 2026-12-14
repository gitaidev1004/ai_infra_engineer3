"""동시 요청 수를 늘려 가며 처리량과 지연의 변화를 보는 부하 시험기."""
import asyncio, json, sys, time
from pathlib import Path
from bench_llm import measure_once, percentile
LEVELS = [1, 2, 4, 8, 16]
async def one_round(concurrency, total, max_tokens=64):
    """동시 요청 수를 고정하고 total건을 보낸다."""
    gate = asyncio.Semaphore(concurrency)      # 동시 수를 지키는 문지기
    async def worker():
        async with gate:
            return await asyncio.to_thread(measure_once, max_tokens=max_tokens)
    started = time.perf_counter()
    results = await asyncio.gather(*[worker() for _ in range(total)])
    elapsed = time.perf_counter() - started
    good = [r for r in results if r["ok"]]
    t = [r["ttft_ms"] for r in good] or [0.0]
    return {"concurrency": concurrency, "ok": len(good),
            "failed": len(results) - len(good),
            "rps": round(len(good) / elapsed, 2),
            "total_tps": round(sum(r["tokens"] for r in good) / elapsed, 1),
            "ttft_avg_ms": round(sum(t) / len(t), 1),
            "ttft_p95_ms": round(percentile(t, 95), 1)}
async def main_async(per_level):
    rows = []
    print(f"{'동시':>4}{'성공':>6}{'초당요청':>10}{'총TPS':>9}"
          f"{'TTFT평균':>10}{'TTFT p95':>10}")
    for c in LEVELS:
        r = await one_round(c, max(per_level, c))
        rows.append(r)
        print(f"{c:>4}{r['ok']:>6}{r['rps']:>10.2f}{r['total_tps']:>9.1f}"
              f"{r['ttft_avg_ms']:>10.1f}{r['ttft_p95_ms']:>10.1f}")
        await asyncio.sleep(1.0)       # 서버가 숨 돌릴 틈을 준다
    return rows
def find_saturation(rows):   # 처리량이 5% 넘게 는 마지막 지점
    best = None
    for r in rows:
        if r["ok"] and (best is None or r["total_tps"] > best["total_tps"] * 1.05):
            best = r
    return best
def main():
    rows = asyncio.run(main_async(int(sys.argv[1]) if len(sys.argv) > 1 else 8))
    best = find_saturation(rows)
    if best:
        print(f" 포화점 : 동시 {best['concurrency']}개  총 {best['total_tps']} TPS"
              f"  TTFT p95 {best['ttft_p95_ms']} ms")
    Path("result_load.json").write_text(json.dumps(rows, ensure_ascii=False),
                                        encoding="utf-8")
    return 0
sys.exit(main()) if __name__ == "__main__" else None
