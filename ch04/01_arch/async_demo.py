"""동기 호출과 비동기 호출의 차이를 직접 재어 보는 프로그램."""
import asyncio
import time

def blocking_infer(n: int) -> int:
    time.sleep(0.2)          # 실제로는 GPU가 계산하는 시간
    return n * n

async def run_blocking() -> None:
    t0 = time.perf_counter()
    for i in range(5):
        blocking_infer(i)
    print(f"순서대로 5건 : {(time.perf_counter() - t0) * 1000:.0f}ms")

async def run_threaded() -> None:
    t0 = time.perf_counter()
    await asyncio.gather(
        *[asyncio.to_thread(blocking_infer, i) for i in range(5)])
    print(f"스레드로 5건 : {(time.perf_counter() - t0) * 1000:.0f}ms")

asyncio.run(run_blocking())
asyncio.run(run_threaded())
