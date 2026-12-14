"""실습용 분류 모델을 정의하고 가중치 파일을 만드는 프로그램."""
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

CLASS_NAMES = ["정상", "과열", "진동", "누유", "소음"]
INPUT_SIZE = 8
OUT_DIR = Path("models")

class SensorNet(nn.Module):
    """센서 값 8개를 받아 설비 상태 5가지 중 하나로 분류한다."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUT_SIZE, 32)   # 8 -> 32
        self.relu = nn.ReLU()                  # 음수를 0으로 눌러 준다
        self.dropout = nn.Dropout(0.2)         # 학습 때만 동작한다
        self.fc2 = nn.Linear(32, len(CLASS_NAMES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """입력 x를 층 순서대로 통과시켜 점수 5개를 돌려준다."""
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    torch.manual_seed(0)
    # 앞 세 값의 합으로 상태가 정해지는 가짜 데이터를 만든다.
    x = torch.randn(400, INPUT_SIZE)
    y = torch.bucketize(x[:, :3].sum(dim=1),
                        torch.tensor([-1.5, -0.5, 0.5, 1.5]))

    model = SensorNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    model.train()                       # 학습 모드로 바꾼다
    for epoch in range(1, 61):
        optimizer.zero_grad()           # 지난 기울기를 지운다
        loss = criterion(model(x), y)   # 순전파 + 손실 계산
        loss.backward()                 # 역전파
        optimizer.step()                # 가중치 갱신
        if epoch % 20 == 0:
            print(f"  epoch {epoch:3d}  loss {loss.item():.4f}")

    # ① 서빙용 — 가중치만 저장한다.
    torch.save(model.state_dict(), OUT_DIR / "weights.pth")
    # ② 학습 재개용 — 여러 정보를 묶어 체크포인트로 저장한다.
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": 60, "class_names": CLASS_NAMES,
                "saved_at": datetime.now().isoformat(timespec="seconds")},
               OUT_DIR / "ckpt.pth")
    for name in ("weights.pth", "ckpt.pth"):
        print(f"[저장] {name}  "
              f"{(OUT_DIR / name).stat().st_size / 1024:.1f} KB")

if __name__ == "__main__":
    main()
