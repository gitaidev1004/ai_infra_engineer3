"""한 건씩 추론과 배치 추론의 속도를 비교하는 프로그램."""
import time

import torch

from loader import load_model, pick_device
from model_def import INPUT_SIZE

TOTAL = 2000
BATCH_SIZES = [1, 8, 32, 128]

def run(model, data: torch.Tensor, batch_size: int) -> float:
    """데이터를 batch_size씩 잘라 추론하고 걸린 시간을 돌려준다."""
    use_cuda = data.device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():          # 기울기 계산을 끈다
        for i in range(0, len(data), batch_size):
            _ = model(data[i:i + batch_size])   # 앞에서부터 잘라 낸다

    if use_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - start

def main() -> None:
    device = pick_device()
    model = load_model("models/weights.pth", device)
    torch.manual_seed(7)
    data = torch.randn(TOTAL, INPUT_SIZE, device=device)

    print(f"디바이스 {device} / 전체 {TOTAL}건")
    for size in BATCH_SIZES:
        seconds = run(model, data, size)
        calls = (TOTAL + size - 1) // size   # 올림 나눗셈
        print(f"{size:>6}{calls:>10,}회{seconds:>9.3f}초"
              f"{TOTAL / seconds:>12,.0f}건/초")

if __name__ == "__main__":
    main()
