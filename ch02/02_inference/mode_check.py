"""train 모드와 eval 모드의 차이를 눈으로 확인하는 프로그램."""
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
x = torch.ones(1, 4)
torch.manual_seed(0)

model.train()                      # 학습 모드 — Dropout이 동작한다
print("train 1회차:", model(x).tolist())
print("train 2회차:", model(x).tolist())

model.eval()                       # 평가 모드 — Dropout이 꺼진다
with torch.inference_mode():
    print("eval  1회차:", model(x).tolist())
    print("eval  2회차:", model(x).tolist())
