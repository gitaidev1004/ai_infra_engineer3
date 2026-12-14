"""디바이스를 고르고 CPU와 GPU의 계산 속도를 비교하는 프로그램."""
import time

import torch

SIZE, REPEAT = 2048, 20

def pick_device(prefer_gpu: bool = True) -> torch.device:
    """GPU가 있으면 GPU를, 없으면 CPU를 고른다."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

def benchmark(device: torch.device) -> float:
    """행렬 곱셈을 반복하고 걸린 시간을 돌려준다."""
    a = torch.randn(SIZE, SIZE, device=device)
    c = torch.randn(SIZE, SIZE, device=device)

    _ = a @ c                       # 첫 실행은 준비 시간이라 버린다
    if device.type == "cuda":
        torch.cuda.synchronize()    # 계산이 끝날 때까지 기다린다

    start = time.perf_counter()
    for _ in range(REPEAT):
        _ = a @ c
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start

def main() -> None:
    x = torch.tensor([1.0, 2.0, 3.0])
    dev = pick_device()
    print(f"디바이스 {dev} / 원본 {x.device} -> 옮긴 뒤 {x.to(dev).device}")
    print(f"CPU 행렬곱 : {benchmark(torch.device('cpu')):.3f}초")
    if torch.cuda.is_available():
        print(f"GPU 행렬곱 : {benchmark(torch.device('cuda:0')):.3f}초")
    else:
        print("GPU가 없어 CPU 결과만 측정했다.")

if __name__ == "__main__":
    main()
