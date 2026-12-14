"""모델 수명주기를 관리하는 서빙 API."""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from fake_model import FakeLLM
from schemas import GenerateIn, GenerateOut, HealthOut

# 모델을 담아 둘 상자. 사전을 쓰면 다른 모듈에서도 참조하기 쉽다.
STATE: dict[str, FakeLLM | None] = {"model": None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model = FakeLLM("demo-1b")
    model.load()                      # ① 여기서 한 번만 읽는다
    STATE["model"] = model
    yield                             # ② 이 지점부터 요청을 받는다
    model.unload()                    # ③ 서버를 끌 때 정리한다
    STATE["model"] = None

app = FastAPI(title="LLM 서빙 API", version="0.1.0", lifespan=lifespan)

def health() -> HealthOut:
    model = STATE["model"]
    ready = bool(model and model.ready)
    return HealthOut(status="ok" if ready else "loading", model_ready=ready)

@app.post("/v1/generate", response_model=GenerateOut)
def generate(body: GenerateIn) -> GenerateOut:
    model = STATE["model"]
    if model is None or not model.ready:
        raise HTTPException(status_code=503, detail="모델이 준비되지 않았다")
    t0 = time.perf_counter()
    tokens = model.generate(body.prompt, body.max_tokens)
    return GenerateOut(
        model=model.name,
        text=" ".join(tokens),
        usage={"prompt_tokens": len(body.prompt.split()),
               "completion_tokens": len(tokens)},
        elapsed_ms=int((time.perf_counter() - t0) * 1000))
