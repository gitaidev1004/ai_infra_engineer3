"""인증·제한·로그를 모두 갖춘 서빙 API."""
from fastapi import Depends, FastAPI, Request

from access_log import access_log
from app_ratelimit import guard
from limits import body_size_guard, check_prompt, estimate_tokens
from schemas import GenerateIn
from serve_app import STATE, lifespan   # 4.2절의 모델 적재를 다시 쓴다

app = FastAPI(title="LLM 서빙 API(완성)", lifespan=lifespan)

# 안쪽부터 바깥쪽 순서로 등록한다. 마지막에 등록한 것이 가장 바깥이다.
app.middleware("http")(body_size_guard)
app.middleware("http")(access_log)

@app.post("/v1/generate")
def generate(body: GenerateIn, request: Request,
             who: dict = Depends(guard)):
    bad = check_prompt(body.prompt, body.max_tokens)
    if bad is not None:
        return bad
    tokens = STATE["model"].generate(body.prompt, body.max_tokens)

    # 로그 미들웨어가 읽어 갈 수 있도록 토큰 수를 적어 둔다.
    request.state.in_tokens = estimate_tokens(body.prompt)
    request.state.out_tokens = len(tokens)
    return {"owner": who["owner"], "text": " ".join(tokens)}
