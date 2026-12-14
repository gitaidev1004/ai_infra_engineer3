"""여러 장의 GPU를 확인하고 각각에 작업을 올려 보는 예제."""
import torch


def list_devices() -> list[int]:
    """사용할 수 있는 GPU 번호 목록을 돌려준다."""
    if not torch.cuda.is_available():
        return []
    return list(range(torch.cuda.device_count()))


def show_memory(index: int) -> None:
    """특정 GPU의 메모리 사용 현황을 출력한다."""
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)

    free_gb = free_bytes / (1024 ** 3)
    total_gb = total_bytes / (1024 ** 3)
    used_gb = total_gb - free_gb

    print(f"[GPU {index}] 사용 {used_gb:5.1f} GB / "
          f"전체 {total_gb:5.1f} GB")


def put_tensor_on_each(size: int = 2048) -> None:
    """GPU마다 행렬을 하나씩 올려 동작을 확인한다."""
    devices = list_devices()

    if not devices:
        print("GPU가 없어 CPU로 계산합니다.")
        x = torch.randn(size, size)
        print("CPU 계산 결과 모양 :", tuple((x @ x).shape))
        return

    for index in devices:
        device = torch.device(f"cuda:{index}")

        # 이 GPU 위에 행렬을 만들고 곱셈을 한 번 수행한다.
        x = torch.randn(size, size, device=device)
        y = x @ x
        torch.cuda.synchronize(device)   # 계산이 끝날 때까지 기다린다

        print(f"[GPU {index}] 계산 완료, 결과 모양 {tuple(y.shape)}")
        show_memory(index)

        del x, y                          # 메모리를 돌려준다
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("확인된 GPU 번호 :", list_devices())
    print()
    put_tensor_on_each()
