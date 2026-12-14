"""요청 큐와 마이크로 배치를 asyncio로 흉내 낸 실험 프로그램."""
import asyncio
import time

# 큐의 최대 길이. 가득 차면 put()이 기다린다.
QUEUE: asyncio.Queue = asyncio.Queue(maxsize=32)

MAX_BATCH = 4        # 한 번에 묶을 최대 건수
MAX_WAIT = 0.05      # 더 기다릴 최대 시간(초) = 50ms

async def gpu_forward(prompts: list[str]) -> list[str]:
    await asyncio.sleep(0.10 + 0.01 * len(prompts))
    return [p.upper() for p in prompts]

async def batch_worker() -> None:
    while True:
        first = await QUEUE.get()       # 한 건이 올 때까지 기다린다
        batch = [first]
        t0 = time.perf_counter()

        # 조건 두 개 중 먼저 걸리는 쪽에서 모으기를 멈춘다
        while len(batch) < MAX_BATCH:
            left = MAX_WAIT - (time.perf_counter() - t0)
            if left <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(QUEUE.get(), left))
            except asyncio.TimeoutError:
                break
        outs = await gpu_forward([p for p, _ in batch])
        print(f"  [배치] {len(batch)}건 묶어 계산")
        for (_, fut), out in zip(batch, outs):
            fut.set_result(out)         # 기다리던 요청에게 결과를 건넨다

async def handle(i: int) -> None:
    fut = asyncio.get_running_loop().create_future()
    await QUEUE.put((f"req{i}", fut))
    t0 = time.perf_counter()
    out = await fut
    print(f"요청 {i:2d} -> {out}  "
          f"({(time.perf_counter() - t0) * 1000:.0f}ms)")

async def main() -> None:
    worker = asyncio.create_task(batch_worker())
    await asyncio.gather(*[handle(i) for i in range(1, 13)])
    worker.cancel()

asyncio.run(main())
