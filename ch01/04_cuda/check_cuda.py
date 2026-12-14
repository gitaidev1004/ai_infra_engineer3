"""PyTorch에서 CUDA 환경이 제대로 잡혔는지 점검하는 프로그램."""
import torch


def print_header(title: str) -> None:
    """구분선과 제목을 출력한다."""
    print()
    print("=" * 46)
    print(title)
    print("=" * 46)


def show_basic_info() -> None:
    """PyTorch와 CUDA의 기본 정보를 출력한다."""
    print_header("기본 정보")
    print("PyTorch 버전   :", torch.__version__)
    print("CUDA 사용 가능 :", torch.cuda.is_available())

    # CUDA가 없으면 아래 값들은 의미가 없으므로 여기서 끝낸다.
    if not torch.cuda.is_available():
        print("빌드된 CUDA   :", torch.version.cuda)
        print()
        print("GPU를 찾지 못했습니다. CPU 모드로 동작합니다.")
        return

    print("빌드된 CUDA    :", torch.version.cuda)
    print("cuDNN 버전     :", torch.backends.cudnn.version())
    print("GPU 개수       :", torch.cuda.device_count())


def show_device_info() -> None:
    """GPU 장치별 상세 정보를 출력한다."""
    if not torch.cuda.is_available():
        return

    print_header("장치 정보")
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        vram_gb = prop.total_memory / (1024 ** 3)

        print(f"[GPU {i}] {prop.name}")
        print(f"  연산 능력 : {prop.major}.{prop.minor}")
        print(f"  SM 개수   : {prop.multi_processor_count}")
        print(f"  전체 VRAM : {vram_gb:.1f} GB")


def run_small_test() -> None:
    """작은 행렬 곱을 실행해 실제로 계산이 되는지 확인한다."""
    print_header("동작 시험")

    # GPU가 있으면 cuda, 없으면 cpu를 쓴다.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("사용할 장치 :", device)

    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)
    c = a @ b          # @ 는 행렬 곱 기호다

    print("결과 모양   :", tuple(c.shape))
    print("결과 합     :", float(c.sum()))
    print("계산이 정상적으로 끝났습니다.")


if __name__ == "__main__":
    show_basic_info()
    show_device_info()
    run_small_test()
