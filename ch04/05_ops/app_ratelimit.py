"""호출 횟수를 확인하는 두 번째 관문 — app_full.py가 가져다 쓴다."""
from fastapi import Depends, HTTPException, Request

import ratelimit
from auth import require_key

def guard(request: Request, who: dict = Depends(require_key)) -> dict:
    ok, wait = ratelimit.check(who["owner"], who["tier"])
    if not ok:
        raise HTTPException(
            status_code=429,
            detail=f"요청이 너무 잦다. {wait}초 뒤에 다시 시도하라",
            headers={"Retry-After": str(int(wait) + 1)})
    return who
