"""GPU 메모리 사용량이 변하는 모습을 단계별로 보여 주는 프로그램."""
import torch

from device_util import pick_device

MB = 1024 * 1024

def report(step: str) -> None:
    """현재 GPU 메모리 상태를 한 줄로 출력한다."""
    if not torch.cuda.is_available():
        print(f"{step:<22} (CPU 모드라 측정할 메모리가 없다)")
        return
    print(f"{step:<22} "
          f"사용 {torch.cuda.memory_allocated() / MB:7.1f}MB  "
          f"확보 {torch.cuda.memory_reserved() / MB:7.1f}MB  "
          f"최고 {torch.cuda.max_memory_allocated() / MB:7.1f}MB")

def main() -> None:
    dev = pick_device()
    report("① 시작 시점")

    # 1024 x 1024 float32 = 4MB 짜리 Tensor 100개 => 약 400MB
    blocks = [torch.randn(1024, 1024, device=dev) for _ in range(100)]
    report("② Tensor 100개 생성")

    del blocks[:50]            # 참조를 놓으면 PyTorch가 자리를 회수한다
    report("③ 절반 삭제")

    blocks.clear()
    report("④ 전부 삭제")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()   # 빈 구역까지 드라이버에 반납
    report("⑤ empty_cache 후")

if __name__ == "__main__":
    main()
