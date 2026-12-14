"""요청 크기와 토큰 수를 제한하는 미들웨어와 검사 함수."""
from fastapi import Request
from fastapi.responses import JSONResponse

MAX_BODY_BYTES = 64 * 1024        # 64KB
MAX_PROMPT_CHARS = 2000
MAX_OUTPUT_TOKENS = 256

def error(code: int, kind: str, msg: str, **extra) -> JSONResponse:
    body = {"error": {"type": kind, "message": msg, **extra}}
    return JSONResponse(status_code=code, content=body)

async def body_size_guard(request: Request, call_next):
    raw = request.headers.get("content-length")
    if raw and raw.isdigit() and int(raw) > MAX_BODY_BYTES:
        return error(413, "payload_too_large",
                     f"본문이 {MAX_BODY_BYTES}바이트를 넘었다",
                     received=int(raw), limit=MAX_BODY_BYTES)
    return await call_next(request)

def estimate_tokens(text: str) -> int:
    hangul = sum(1 for ch in text if "가" <= ch <= "힣")
    return int(hangul * 1.5 + (len(text) - hangul) / 4) + 1

def check_prompt(prompt: str, max_tokens: int) -> JSONResponse | None:
    if len(prompt) > MAX_PROMPT_CHARS:
        return error(422, "validation_error",
                     f"프롬프트가 {MAX_PROMPT_CHARS}자를 넘었다",
                     field="prompt", length=len(prompt))
    if estimate_tokens(prompt) + max_tokens > 4096:
        return error(422, "context_too_long",
                     "프롬프트와 답을 합치면 모델 한도를 넘는다", limit=4096)
    return None
