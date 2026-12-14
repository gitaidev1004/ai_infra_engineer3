"""기울기 계산을 끄는 세 가지 방식의 메모리와 속도를 비교하는 프로그램."""
import time
from contextlib import nullcontext

import torch
from torch import nn

from mem_report import pick_device, snapshot, reset_peak, free_cache

BATCH, FEATURES, HIDDEN, REPEAT = 64, 1024, 4096, 30

def pick_guard(mode: str):
    """상황에 맞는 with 블록을 고른다. nullcontext는 아무것도 안 한다."""
    if mode == "no_grad":
        return torch.no_grad()
    if mode == "inference_mode":
        return torch.inference_mode()
    return nullcontext()

def measure(model, x: torch.Tensor, mode: str) -> dict:
    """지정한 방식으로 추론하고 메모리와 시간을 잰다."""
    free_cache()
    reset_peak()
    with pick_guard(mode):
        _ = model(x)                      # 준비 실행
        start = time.perf_counter()
        for _ in range(REPEAT):
            _ = model(x)
        if x.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    return {"mode": mode,
            "peak_mb": round(snapshot().get("peak_mb", 0.0), 1),
            "ms": round(seconds / REPEAT * 1000, 3)}

def main() -> None:
    device = pick_device()
    model = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(),
                          nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                          nn.Linear(HIDDEN, 10)).to(device).eval()
    x = torch.randn(BATCH, FEATURES, device=device)
    print(f"디바이스 {device} / 배치 {BATCH} / {REPEAT}회 평균")

    rows = [measure(model, x, m)
            for m in ("기본", "no_grad", "inference_mode")]
    for row in rows:
        print(f"{row['mode']:<20}{row['peak_mb']:>10.1f}MB{row['ms']:>10.3f}ms")

    base, best = rows[0], rows[-1]
    if base["peak_mb"] > 0:
        saved = (1 - best["peak_mb"] / base["peak_mb"]) * 100
        print(f"메모리 {saved:.1f}% 절약 / 속도 {base['ms'] / best['ms']:.2f}배")

if __name__ == "__main__":
    main()
