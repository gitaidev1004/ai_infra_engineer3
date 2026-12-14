"""모든 오류 응답의 모양을 하나로 맞추는 예외 처리기 모음."""
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("error")

# 상태 코드를 사람이 읽을 수 있는 종류 이름으로 바꾼다.
KIND = {400: "bad_request", 401: "unauthorized", 403: "forbidden",
        413: "payload_too_large", 422: "validation_error",
        429: "rate_limited", 500: "internal_error",
        502: "upstream_error", 503: "not_ready", 504: "timeout"}

def make(code: int, msg: str, req_id: str, **extra) -> JSONResponse:
    body = {"error": {"type": KIND.get(code, "error"), "message": msg,
                      "request_id": req_id, **extra}}
    return JSONResponse(status_code=code, content=body)

def rid(request: Request) -> str:
    return getattr(request.state, "req_id", "-")

def install(app: FastAPI) -> None:

    @app.exception_handler(HTTPException)
    async def on_http(request: Request, exc: HTTPException):
        res = make(exc.status_code, str(exc.detail), rid(request))
        for key, value in (exc.headers or {}).items():
            res.headers[key] = value   # Retry-After 등을 살린다
        return res

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request: Request, exc):
        fields = [{"field": ".".join(str(p) for p in e["loc"][1:]),
                   "reason": e["msg"]} for e in exc.errors()]
        return make(422, "입력값이 규칙에 맞지 않다", rid(request),
                    fields=fields)

    @app.exception_handler(Exception)
    async def on_unknown(request: Request, exc: Exception):
        logger.exception("처리되지 않은 오류 id=%s", rid(request))
        return make(500, "서버 내부에서 오류가 발생했다", rid(request))
