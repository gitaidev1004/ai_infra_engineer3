"""응답시간을 백분위와 막대그래프로 자세히 들여다본다."""
import asyncio
import statistics

from loadtest import one_request, pct

REQUESTS, CONCURRENCY, MAX_TOKENS = 60, 20, 64
BUCKETS = [0.5, 1.0, 1.5, 2.0, 3.0]       # 구간 경계(초)


async def main() -> None:
    sem = asyncio.Semaphore(CONCURRENCY)
    rs = await asyncio.gather(*(one_request(i, MAX_TOKENS, sem)
                                for i in range(REQUESTS)))
    lat = [r["total"] for r in rs]
    ttft = [r["ttft"] for r in rs]

    print(f"요청 {REQUESTS}건 / 동시 {CONCURRENCY} — 응답시간 분포\n")
    print("백분위     응답시간(s)   TTFT(ms)")
    for p in (50, 75, 90, 95, 99):
        print(f"  p{p:<3}      {pct(lat, p):8.3f}   "
              f"{pct(ttft, p) * 1000:8.1f}")
    print(f"  평균       {statistics.mean(lat):8.3f}   "
          f"{statistics.mean(ttft) * 1000:8.1f}")
    print(f"  최대       {max(lat):8.3f}   {max(ttft) * 1000:8.1f}")

    print("\n[응답시간 구간별 건수]")
    edges = [0.0] + BUCKETS + [float("inf")]
    for lo, hi in zip(edges, edges[1:]):
        n = sum(1 for v in lat if lo <= v < hi)
        name = (f"{lo:4.1f}~{hi:4.1f}s" if hi != float("inf")
                else f"{lo:4.1f}s 이상 ")
        bar = "#" * round(n * 40 / REQUESTS)
        print(f"  {name}  {n:>3}건 {bar}")

    slow = statistics.mean(sorted(lat)[-max(1, REQUESTS // 20):])
    print(f"\n가장 느린 5%의 평균은 {slow:.3f}초로, "
          f"중앙값 {pct(lat, 50):.3f}초의 {slow / pct(lat, 50):.1f}배다.")


asyncio.run(main())
