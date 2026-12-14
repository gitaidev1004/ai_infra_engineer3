"""토큰을 하나씩 흘려보내는 스트리밍 서빙 API."""
import asyncio
import json
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from fake_model import WORDS
from schemas import GenerateIn
from serve_app import lifespan        # 모델 적재는 그대로 다시 쓴다

app = FastAPI(title="LLM 스트리밍 API", lifespan=lifespan)

async def token_stream(prompt: str, max_tokens: int) -> AsyncIterator[str]:
    for word in WORDS[:max_tokens]:
        await asyncio.sleep(0.12)          # 토큰 하나를 만드는 시간
        chunk = {"token": word + " "}
        yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
    yield "data: [DONE]\n\n"              # 끝났다는 약속된 신호

@app.post("/v1/generate/stream")
async def generate_stream(body: GenerateIn) -> StreamingResponse:
    return StreamingResponse(
        token_stream(body.prompt, body.max_tokens),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no"})
