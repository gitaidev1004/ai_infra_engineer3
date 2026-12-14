"""동시 요청 수를 단계별로 올려 가며 측정하고 표로 출력한다."""
import asyncio

from loadtest import run_phase

REQUESTS = 40
MAX_TOKENS = 64
LADDER = [1, 2, 4, 8, 16, 32]      # 동시 요청 수를 이 순서로 올린다
SLO_P95 = 2.0                      # 지켜야 할 p95 응답시간(초)


async def main() -> None:
    rows = []
    for c in LADDER:
        r = await run_phase(REQUESTS, c, MAX_TOKENS)
        rows.append(r)
        await asyncio.sleep(0.5)       # 서버가 숨을 돌릴 틈을 준다

    print(f"요청 {REQUESTS}건 x 토큰 {MAX_TOKENS}개 — "
          f"동시 요청 수를 올려 가며 측정\n")
    print(" 동시  전체(s)  TTFT평균  TTFT p95   p95응답   RPS    tok/s")
    print("-" * 60)
    for r in rows:
        print(f"{r['concurrency']:>4}  {r['wall']:>7.2f}  "
              f"{r['ttft_avg']:>8.0f}  {r['ttft_p95']:>8.0f}  "
              f"{r['lat_p95']:>8.2f}  {r['rps']:>5.2f}  {r['tps']:>7.1f}")

    best = max(rows, key=lambda r: r["tps"])
    print(f"\n토큰 처리량이 가장 높은 지점: 동시 {best['concurrency']} "
          f"({best['tps']:.1f} tok/s)")
    ok = [r for r in rows if r["lat_p95"] <= SLO_P95]
    if ok:
        pick = max(ok, key=lambda r: r["tps"])
        print(f"p95 {SLO_P95}초 이내를 지키면서 가장 빠른 지점: "
              f"동시 {pick['concurrency']} ({pick['tps']:.1f} tok/s, "
              f"p95 {pick['lat_p95']:.2f}s)")


asyncio.run(main())
