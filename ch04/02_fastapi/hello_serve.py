"""FastAPI로 만드는 가장 작은 서빙 API."""
from fastapi import FastAPI

# app이 서버 본체이다. title과 version은 자동 문서에 그대로 나온다.
app = FastAPI(title="LLM 서빙 API", version="0.1.0")

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

@app.get("/v1/models")
def list_models() -> dict:
    return {"object": "list",
            "data": [{"id": "demo-1b", "object": "model"}]}
