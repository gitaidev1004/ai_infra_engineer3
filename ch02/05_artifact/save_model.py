"""모델을 세 가지 방식으로 저장하고 비교하는 프로그램."""
from pathlib import Path

import torch
from torch import nn

OUT_DIR = Path("store")
INPUT_SIZE, NUM_CLASSES = 16, 4

class TinyNet(nn.Module):
    """저장 실습에 쓸 아주 작은 분류 모델."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(INPUT_SIZE, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    model = TinyNet().eval()

    # ① state_dict만 저장 — 가장 권장되는 방식
    torch.save(model.state_dict(), OUT_DIR / "a_state_dict.pth")
    # ② 모델 객체 전체 저장 — 간편하지만 환경에 민감
    torch.save(model, OUT_DIR / "b_whole_model.pth")
    # ③ TorchScript 저장 — 파이썬 없이 실행 가능
    torch.jit.trace(model, torch.randn(1, INPUT_SIZE)).save(
        OUT_DIR / "c_scripted.pt")

    for name in ("a_state_dict.pth", "b_whole_model.pth", "c_scripted.pt"):
        print(f"  {name:<20}{(OUT_DIR / name).stat().st_size / 1024:7.1f} KB")

    # 저장한 파일이 원본과 같은 답을 내는지 확인한다.
    test = torch.randn(2, INPUT_SIZE)
    loaded = TinyNet()
    loaded.load_state_dict(torch.load(OUT_DIR / "a_state_dict.pth",
                                      map_location="cpu", weights_only=True))
    with torch.inference_mode():
        same = torch.allclose(model(test), loaded.eval()(test))
    print("① 결과가 원본과 같은가 :", same)

if __name__ == "__main__":
    main()
