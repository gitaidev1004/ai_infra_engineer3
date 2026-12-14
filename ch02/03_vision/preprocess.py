"""사진 파일을 모델 입력 Tensor로 바꾸는 과정을 단계별로 보는 프로그램."""
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# ImageNet으로 학습한 모델이 공통으로 쓰는 값
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SAMPLE = Path("sample.jpg")        # 아무 사진이나 이 이름으로 넣어 둔다

def build_transform() -> transforms.Compose:
    """네 단계를 순서대로 묶은 전처리 규칙을 만든다."""
    return transforms.Compose([
        transforms.Resize(256),           # 짧은 쪽을 256으로
        transforms.CenterCrop(224),       # 가운데 224x224 잘라내기
        transforms.ToTensor(),            # 0~255 -> 0.0~1.0, HWC -> CHW
        transforms.Normalize(mean=MEAN, std=STD)])

def describe(tag: str, t: torch.Tensor) -> None:
    """Tensor의 모양과 값 범위를 한 줄로 출력한다."""
    print(f"  {tag:<14} shape={str(tuple(t.shape)):<18} "
          f"범위 {t.min():6.3f} ~ {t.max():6.3f}  평균 {t.mean():6.3f}")

def main() -> None:
    img = Image.open(SAMPLE).convert("RGB")               # ① 열기
    cropped = transforms.CenterCrop(224)(transforms.Resize(256)(img))
    print(f"② 크기 맞추기 : {img.size} -> {cropped.size}")

    tensor = transforms.ToTensor()(cropped)               # ③ Tensor로
    describe("③ ToTensor", tensor)
    normalized = build_transform()(img)                   # ④ 정규화까지
    describe("④ Normalize", normalized)
    describe("배치 차원 추가", normalized.unsqueeze(0))

if __name__ == "__main__":
    main()
