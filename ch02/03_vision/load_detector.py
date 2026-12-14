"""객체 탐지 모델을 올리고 출력 구조를 확인하는 프로그램."""
import torch
from torchvision.models import detection

from load_cnn import pick_device

def load_detector(device: torch.device, score_min: float = 0.5):
    """사전 학습된 Faster R-CNN 모델을 추론 준비 상태로 돌려준다."""
    weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    # box_score_thresh: 이 점수보다 낮은 상자는 아예 버린다.
    model = detection.fasterrcnn_resnet50_fpn(
        weights=weights, box_score_thresh=score_min)
    model.to(device)
    model.eval()
    return model, weights.meta["categories"]

def main() -> None:
    device = pick_device()
    model, categories = load_detector(device)
    print(f"디바이스 {device} / 찾을 수 있는 종류 {len(categories)}가지")

    # 탐지 모델은 크기가 제각각인 사진 "목록"을 받는다.
    fake = [torch.rand(3, 480, 640, device=device),
            torch.rand(3, 300, 400, device=device)]
    with torch.inference_mode():
        outputs = model(fake)

    for i, out in enumerate(outputs):
        print(f"  [{i}번] " + str({k: tuple(v.shape) for k, v in out.items()}))

if __name__ == "__main__":
    main()
