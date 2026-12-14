"""PyTorch가 GPU를 제대로 쓰는지 확인하고 간단한 속도까지 재는 프로그램."""
import sys, time
try:
    import torch
except ImportError:
    torch = None
def pick_device():   # 쓸 수 있는 장치를 고른다. GPU가 없으면 CPU로 내려간다.
    if torch is not None and torch.cuda.is_available():
        return "cuda:0"
    return "cpu"
def benchmark(device, size=4096, repeat=5):   # 같은 크기의 행렬곱을 여러 번 돌려 평균 시간을 잰다.
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    torch.matmul(a, b)                 # 첫 회는 준비 운동이라 재지 않는다
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeat):
        torch.matmul(a, b)
    if device.startswith("cuda"):
        torch.cuda.synchronize()       # 끝날 때까지 기다려야 참값이 나온다
    elapsed = (time.perf_counter() - started) / repeat
    return elapsed, 2 * size ** 3 / elapsed / 1e12
def main():
    if torch is None:
        print("PyTorch가 설치되지 않았다. 먼저 설치한다.")
        return 1
    device = pick_device()
    print(f" torch {torch.__version__} / CUDA {torch.version.cuda}")
    print(f" GPU 사용 가능 : {torch.cuda.is_available()} / 장치 : {device}")
    elapsed, tflops = benchmark(device)
    print(f" 4096x4096 행렬곱 평균 {elapsed * 1000:.1f} ms ≈ {tflops:.2f} TFLOPS")
    return 0
if __name__ == "__main__":
    sys.exit(main())
