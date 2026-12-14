"""asyncio로 동시 요청을 보내 TTFT·TPS·p95 응답시간을 측정한다."""
import argparse
import asyncio
import json
import statistics
import time

HOST, PORT, PATH = "127.0.0.1", 8900, "/v1/completions"


async def one_request(index: int, max_tokens: int,
                      sem: asyncio.Semaphore) -> dict:
    """요청 한 건을 보내고 TTFT·전체시간·받은 토큰 수를 돌려준다."""
    async with sem:
        payload = json.dumps({"prompt": f"질문 {index}",
                              "max_tokens": max_tokens}).encode()
        head = (f"POST {PATH} HTTP/1.1\r\n"
                f"Host: {HOST}:{PORT}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n").encode()

        t0 = time.perf_counter()
        reader, writer = await asyncio.open_connection(HOST, PORT)
        writer.write(head + payload)
        await writer.drain()

        await reader.readuntil(b"\r\n\r\n")    # 응답 헤더를 끝까지 읽는다
        first = await reader.readline()        # 첫 토큰이 담긴 줄
        ttft = time.perf_counter() - t0        # 여기까지가 TTFT다

        tokens = 1 if first.startswith(b"data:") else 0
        tokens += (await reader.read()).count(b"data:")
        total = time.perf_counter() - t0

        writer.close()
        await writer.wait_closed()
        return {"ttft": ttft, "total": total, "tokens": tokens}


def pct(values, p: float) -> float:
    """정렬한 값 중 p 퍼센트 지점의 값을 돌려준다."""
    xs = sorted(values)
    k = min(len(xs) - 1, int(round((len(xs) - 1) * p / 100)))
    return xs[k]


async def run_phase(requests: int, concurrency: int,
                    max_tokens: int) -> dict:
    """요청을 한 묶음 보내고 집계 결과를 딕셔너리로 돌려준다."""
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    rs = await asyncio.gather(*(one_request(i, max_tokens, sem)
                                for i in range(requests)))
    wall = time.perf_counter() - t0

    ttfts = [r["ttft"] for r in rs]
    totals = [r["total"] for r in rs]
    toks = sum(r["tokens"] for r in rs)
    return {"concurrency": concurrency, "wall": wall,
            "ttft_avg": statistics.mean(ttfts) * 1000,
            "ttft_p95": pct(ttfts, 95) * 1000,
            "lat_avg": statistics.mean(totals),
            "lat_p95": pct(totals, 95),
            "rps": requests / wall, "tps": toks / wall, "tokens": toks}


def report(label: str, r: dict, requests: int, max_tokens: int) -> None:
    """측정 결과를 사람이 읽을 형태로 출력한다."""
    print(f"[{label}] 요청 {requests}건 / 동시 {r['concurrency']} / "
          f"토큰 {max_tokens}")
    print(f"  전체 소요      {r['wall']:8.2f} s")
    print(f"  TTFT 평균      {r['ttft_avg']:8.1f} ms")
    print(f"  TTFT p95       {r['ttft_p95']:8.1f} ms")
    print(f"  응답시간 평균  {r['lat_avg']:8.2f} s")
    print(f"  응답시간 p95   {r['lat_p95']:8.2f} s")
    print(f"  처리량(RPS)    {r['rps']:8.2f} req/s")
    print(f"  토큰 처리량    {r['tps']:8.1f} tok/s  (총 {r['tokens']} 토큰)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--label", default="기본")
    a = ap.parse_args()
    result = asyncio.run(run_phase(a.requests, a.concurrency, a.max_tokens))
    report(a.label, result, a.requests, a.max_tokens)
