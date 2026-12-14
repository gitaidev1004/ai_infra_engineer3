"""vLLM 앞에 세워 OpenAI 규격으로 열어 주는 게이트웨이."""
import os, time
from collections import deque
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen2.5-1.5B-Instruct")
RECENT = deque(maxlen=200)          # 최근 200건만 남긴다
app = FastAPI(title="LLM 게이트웨이", version="1.0.0")
client = httpx.AsyncClient(base_url=VLLM_URL, timeout=httpx.Timeout(120.0))
class Message(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str
class ChatRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[Message]
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False
@app.get("/healthz")
async def healthz():   # 게이트웨이와 vLLM이 모두 살아 있는지 본다
    try:
        alive = (await client.get("/health", timeout=3.0)).status_code == 200
    except httpx.HTTPError:
        alive = False
    return {"status": "ok" if alive else "degraded", "upstream_alive": alive}
@app.get("/metrics")
def metrics():   # 최근 요청의 TTFT와 생성 속도를 요약한다
    t = sorted(r["ttft_ms"] for r in RECENT)
    if not t:
        return {"count": 0}
    return {"count": len(t), "ttft_ms_avg": round(sum(t) / len(t), 1),
            "ttft_ms_p95": round(t[int(len(t) * 0.95) - 1], 1),
            "tps_avg": round(sum(r["tps"] for r in RECENT) / len(RECENT), 1)}
@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]}
@app.get("/")
def index():
    return FileResponse("web/chat.html")
@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):   # OpenAI 규격 그대로 받아 넘긴다
    if sum(len(m.content) for m in req.messages) > 8000:
        raise HTTPException(status_code=413, detail="입력이 너무 길다.")
    payload = req.model_dump()
    if req.stream:
        return StreamingResponse(relay(payload), media_type="text/event-stream")
    res = await client.post("/v1/chat/completions", json=payload)
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail="vLLM 응답 오류")
    return res.json()
async def relay(payload):   # 받은 조각을 모으지 않고 바로 흘려보낸다
    started, first_at, tokens = time.perf_counter(), None, 0
    async with client.stream("POST", "/v1/chat/completions", json=payload) as res:
        async for line in res.aiter_lines():
            if not line.startswith("data: "):
                continue
            first_at = first_at or time.perf_counter()
            if line.strip() != "data: [DONE]":
                tokens += 1
                yield line + "\n\n"
    ttft = ((first_at or time.perf_counter()) - started) * 1000
    gen = max(time.perf_counter() - started - ttft / 1000, 1e-6)
    RECENT.append({"ttft_ms": round(ttft, 1), "tps": round(tokens / gen, 1)})
    yield "data: [DONE]\n\n"
