"""사용자와 vLLM 사이에 서는 중계 API 서버."""
import sys
from contextlib import asynccontextmanager
sys.path.append("../03_frameworks")

import backend_config
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

CONF = backend_config.load()
client = httpx.AsyncClient(base_url=CONF["base_url"], timeout=120.0)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    max_tokens: int = Field(default=128, ge=1, le=512)

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[게이트웨이] {CONF['name']} 백엔드에 연결한다")
    yield
    await client.aclose()


app = FastAPI(title="LLM 게이트웨이", version="0.2.0", lifespan=lifespan)


def to_payload(body: AskIn, stream: bool) -> dict:
    return {"model": CONF["model"],
            "messages": [
                {"role": "system", "content": "너는 한국어로 답한다."},
                {"role": "user", "content": body.question}],
            "max_tokens": body.max_tokens, "stream": stream}


@app.post("/ask")
async def ask(body: AskIn) -> dict:
    try:
        res = await client.post("/chat/completions",
                                json=to_payload(body, False))
    except httpx.RequestError as err:
        raise HTTPException(502, f"모델 서버에 닿지 못했다: {err!r}")
    if res.status_code != 200:
        raise HTTPException(502, res.text[:300])
    data = res.json()
    return {"answer": data["choices"][0]["message"]["content"],
            "usage": data.get("usage", {})}


@app.post("/ask/stream")
async def ask_stream(body: AskIn) -> StreamingResponse:

    async def relay():
        async with client.stream("POST", "/chat/completions",
                                 json=to_payload(body, True)) as res:
            async for line in res.aiter_lines():
                if line:
                    yield line + "\n\n"

    return StreamingResponse(relay(), media_type="text/event-stream")
