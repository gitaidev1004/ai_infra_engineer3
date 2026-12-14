"""Tensor를 만들고 연산하며 모양과 자료형을 확인하는 프로그램."""
import torch

def show(name: str, t: torch.Tensor) -> None:
    """Tensor의 모양, 자료형, 디바이스를 한 줄로 출력한다."""
    print(f"{name:<12} shape={tuple(t.shape)!s:<10} "
          f"dtype={str(t.dtype):<14} device={t.device}")

def main() -> None:
    torch.manual_seed(42)              # 난수를 고정해 결과를 재현한다
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    c = torch.tensor([[10.0, 20.0], [30.0, 40.0]])

    show("a", a)
    show("정수형", torch.arange(6).reshape(2, 3))
    show("float 변환", torch.arange(6).reshape(2, 3).float())

    # 1) 자리끼리 곱하기와 행렬 곱셈은 전혀 다르다.
    print("\na * c =\n", a * c)
    print("a @ c =\n", a @ c)

    # 2) 모양이 달라도 맞춰 주는 브로드캐스팅
    print("a + row =\n", a + torch.tensor([100.0, 200.0]))

    # 3) 통계 함수 — .item()으로 파이썬 숫자를 꺼낸다
    print(f"\n합계 {a.sum().item():.1f}  평균 {a.mean().item():.2f}  "
          f"최댓값 위치 {a.argmax().item()}")

if __name__ == "__main__":
    main()
