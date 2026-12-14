"""요청마다 JSON 한 줄을 남기는 로그 미들웨어."""
import json
import logging
import time
import uuid

from fastapi import Request

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",          # 우리가 만든 JSON만 그대로 찍는다
    handlers=[logging.FileHandler("access.log", encoding="utf-8"),
              logging.StreamHandler()])

logger = logging.getLogger("access")

async def access_log(request: Request, call_next):
    req_id = uuid.uuid4().hex[:12]        # 요청마다 붙이는 짧은 식별자
    request.state.req_id = req_id
    t0 = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "id": req_id, "method": request.method,
               "path": request.url.path, "status": status,
               "ms": int((time.perf_counter() - t0) * 1000)}
        for key in ("owner", "tier", "in_tokens", "out_tokens"):
            rec[key] = getattr(request.state, key, "-")
        logger.info(json.dumps(rec, ensure_ascii=False))

    # 문의할 때 쓸 수 있도록 식별자를 응답 헤더에도 넣는다.
    response.headers["X-Request-Id"] = req_id
    return response
