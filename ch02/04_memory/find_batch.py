"""안전한 최대 배치 크기를 측정으로 찾아내는 프로그램."""
import json
import time
from pathlib import Path

import torch
from torch import nn

from mem_report import pick_device, snapshot, reset_peak, free_cache

FEATURES, HIDDEN = 1024, 4096
CANDIDATES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SAFETY = 0.80            # 남은 메모리의 80%까지만 쓴다

def try_batch(model, size: int, device: torch.device) -> dict | None:
    """한 배치 크기로 추론해 보고 결과를 돌려준다. 실패하면 None."""
    free_cache()
    reset_peak()
    try:
        x = torch.randn(size, FEATURES, device=device)
        with torch.inference_mode():
            _ = model(x)                  # 준비 실행은 시간에서 뺀다
            start = time.perf_counter()
            for _ in range(10):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
    except torch.OutOfMemoryError:
        free_cache()                      # 실패도 정보로 쓴다
        return None
    peak = snapshot().get("peak_mb", 0.0)
    return {"peak_mb": round(peak, 1), "per_sec": size * 10 / seconds}

def main() -> None:
    device = pick_device()
    model = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(),
                          nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                          nn.Linear(HIDDEN, 10)).to(device).eval()
    data = snapshot()
    limit = data["free_gb"] * 1024 * SAFETY if data["gpu"] else 0.0
    print(f"디바이스 {device} / 안전 한도 {limit:.0f}MB")

    best = 1
    for size in CANDIDATES:
        result = try_batch(model, size, device)
        if result is None:
            print(f"{size:>6}  측정 실패 (OOM)")
            break
        over = data["gpu"] and result["peak_mb"] > limit
        print(f"{size:>6}{result['peak_mb']:>10.1f}MB"
              f"{result['per_sec']:>12,.0f}건"
              f"{'한도 초과' if over else '안전':>8}")
        if over:
            break
        best = size

    print(f"권장 배치 크기 : {best}")
    Path("batch_config.json").write_text(
        json.dumps({"batch_size": best}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
