"""서빙 API에 동시 요청을 보내 처리 시간을 재는 부하 시험기."""
import asyncio
import time

import httpx

URL = "http://127.0.0.1:8000/v1/generate"
BODY = {"prompt": "GPU 서빙이란?", "max_tokens": 6}

async def one(client, no: int) -> None:
    t0 = time.perf_counter()
    res = await client.post(URL, json=BODY, timeout=30.0)
    spent = (time.perf_counter() - t0) * 1000
    print(f"요청 {no}: {res.status_code}  {spent:6.0f}ms")

async def main() -> None:
    async with httpx.AsyncClient() as client:
        t0 = time.perf_counter()
        await asyncio.gather(*[one(client, i) for i in range(1, 6)])
        print(f"전체 : {(time.perf_counter() - t0) * 1000:.0f}ms")

asyncio.run(main())
