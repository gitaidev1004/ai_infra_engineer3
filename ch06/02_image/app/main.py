"""CNN 분류와 YOLO 검출을 함께 제공하는 GPU 추론 API 서버."""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from cnn_model import CnnClassifier
from preprocess import BadImage, load_image, prepare
from schemas import InferResponse
from yolo_model import YoloDetector
MODELS = {}
@asynccontextmanager
async def lifespan(app):   # 켜질 때 모델을 올리고 꺼질 때 비운다
    started = time.perf_counter()
    MODELS["cnn"], MODELS["yolo"] = CnnClassifier(), YoloDetector()
    print(f"모델 적재 완료 {time.perf_counter() - started:.1f}초")
    yield
    MODELS.clear()
app = FastAPI(title="GPU 이미지 추론 API", version="1.0.0", lifespan=lifespan)
@app.get("/healthz")
def healthz():
    return {"status": "ok", "models": sorted(MODELS),
            "device": MODELS["cnn"].device if "cnn" in MODELS else "loading"}
@app.get("/")
def index():
    return FileResponse("web/index.html")
def run(task, raw, filename, conf):   # 두 창구가 함께 쓰는 처리 흐름
    started = time.perf_counter()
    try:
        image = load_image(raw)
        data = prepare(raw)[0] if task == "classify" else image
    except BadImage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    pre_ms = (time.perf_counter() - started) * 1000
    out = (MODELS["cnn"].classify(data) if task == "classify"
           else MODELS["yolo"].detect(data, conf=conf))
    body = {"task": task, "model": out["model"], "device": out["device"],
            "filename": filename, "image_size": list(image.size),
            "latency": {"preprocess_ms": round(pre_ms, 2),
                        "infer_ms": out["infer_ms"],
                        "total_ms": round((time.perf_counter() - started) * 1000, 2)}}
    body.update({"top": out["top"]} if task == "classify"
                else {"objects": out["objects"], "count": out["count"]})
    return body
@app.post("/api/v1/classify", response_model=InferResponse)
async def classify(file: UploadFile = File(...)):   # 사진이 무엇인지 맞힌다
    return run("classify", await file.read(), file.filename, 0.25)
@app.post("/api/v1/detect", response_model=InferResponse)
async def detect(file: UploadFile = File(...), conf: float = 0.25):
    return run("detect", await file.read(), file.filename, conf)
