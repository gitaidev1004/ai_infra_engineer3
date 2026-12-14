"""미리 학습된 CNN 분류 모델을 내려받아 상태를 확인하는 프로그램."""
import torch
from torchvision import models

def pick_device(prefer_gpu: bool = True) -> torch.device:
    """GPU가 있으면 GPU를, 없으면 CPU를 고른다."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

def load_classifier(device: torch.device):
    """ImageNet으로 학습된 resnet18을 추론 준비 상태로 돌려준다."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    # 전처리 규칙과 라벨 목록이 가중치에 함께 들어 있다.
    return model, weights.transforms(), weights.meta["categories"]

def main() -> None:
    device = pick_device()
    model, preprocess, categories = load_classifier(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"디바이스 {device} / 학습 모드 {model.training}")
    print(f"파라미터 {total:,}개 (약 {total * 4 / 1024 ** 2:.0f}MB)")
    print(f"라벨 {len(categories)}가지 / 예시 {categories[:3]}")

    # 가짜 입력으로 출력 모양을 확인한다. 실제 사진이 없어도 된다.
    dummy = torch.randn(2, 3, 224, 224, device=device)
    with torch.inference_mode():
        out = model(dummy)
    print(f"입력 {tuple(dummy.shape)} -> 출력 {tuple(out.shape)}")

if __name__ == "__main__":
    main()
