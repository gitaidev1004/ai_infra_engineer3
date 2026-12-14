"""저장된 가중치를 읽어 추론 가능한 모델을 만들어 주는 모듈."""
import torch

from model_def import SensorNet, CLASS_NAMES

def pick_device(prefer_gpu: bool = True) -> torch.device:
    """GPU가 있으면 GPU를, 없으면 CPU를 고른다."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

def load_model(weight_path, device=None) -> torch.nn.Module:
    """가중치 파일을 읽어 추론 준비가 끝난 모델을 돌려준다."""
    device = device or pick_device()          # ① 디바이스 결정
    model = SensorNet()                       # ② 빈 뼈대 생성

    # ③ 숫자 읽기 — 항상 CPU로 읽은 뒤 옮긴다
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)  # ④ 숫자 넣기

    model.to(device)                           # ⑤ 추론 준비
    model.eval()
    return model

def load_checkpoint(ckpt_path, device=None) -> tuple:
    """체크포인트에서 모델과 라벨 목록을 함께 꺼낸다."""
    device = device or pick_device()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = SensorNet()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    # 파일에 라벨이 없으면 코드에 적힌 기본값을 쓴다.
    return model, ckpt.get("class_names", CLASS_NAMES), device

if __name__ == "__main__":
    m = load_model("models/weights.pth")
    print("디바이스    :", next(m.parameters()).device)
    print("학습 모드   :", m.training)
    print("파라미터 수 :", sum(p.numel() for p in m.parameters()))
