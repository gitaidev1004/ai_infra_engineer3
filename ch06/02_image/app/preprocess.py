"""업로드된 사진을 모델이 먹을 수 있는 숫자 덩어리로 바꾸는 모듈."""
import io
import numpy as np
from PIL import Image
MAX_BYTES = 8 * 1024 * 1024          # 8MB까지만 받는다
ALLOWED = {"JPEG", "PNG", "BMP", "WEBP"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
class BadImage(ValueError):   # 사진이 아니거나 너무 클 때 쓰는 예외
    pass
def load_image(raw):   # 바이트 덩어리를 PIL 이미지로 연다
    if len(raw) > MAX_BYTES:
        raise BadImage("파일이 너무 크다. 8MB까지만 받는다.")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:
        raise BadImage("사진 파일로 읽을 수 없다.") from exc
    if img.format not in ALLOWED:
        raise BadImage(f"{img.format} 형식은 받지 않는다.")
    return img.convert("RGB")
def resize_center_crop(img, size=224):   # 줄인 뒤 가운데를 오린다
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - size) // 2, (nh - size) // 2
    return img.crop((left, top, left + size, top + size))
def prepare(raw, size=224):   # 전처리해 배열과 원본 크기를 돌려준다
    img = load_image(raw)
    arr = np.asarray(resize_center_crop(img, size), dtype=np.float32) / 255.0
    return np.transpose((arr - MEAN) / STD, (2, 0, 1)), img.size
if __name__ == "__main__":
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (120, 160, 200)).save(buf, format="JPEG")
    arr, original = prepare(buf.getvalue())
    print("원본", original, "→ 배열", arr.shape,
          "값 범위 %.3f ~ %.3f" % (arr.min(), arr.max()))
