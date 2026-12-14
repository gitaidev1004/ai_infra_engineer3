"""API 키를 확인해 누가 부르는지 알아내는 모듈."""
import hashlib
import os

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

def _load_keys() -> dict:
    raw = os.environ.get("API_KEYS", "sk-demo-0001:team-a:free")
    table = {}
    for item in raw.split(","):
        key, owner, tier = item.strip().split(":")
        table[_hash(key)] = {"owner": owner, "tier": tier}
    return table

KEYS = _load_keys()
bearer = HTTPBearer(auto_error=False)   # 헤더가 없어도 직접 처리한다

def require_key(request: Request,
                cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    if cred is None:
        raise HTTPException(status_code=401,
                            detail="Authorization 헤더가 없다",
                            headers={"WWW-Authenticate": "Bearer"})
    info = KEYS.get(_hash(cred.credentials))
    if info is None:
        raise HTTPException(status_code=403, detail="등록되지 않은 API 키이다")

    # 뒤에 올 제한기와 로그가 쓸 수 있도록 요청 객체에 적어 둔다.
    request.state.owner = info["owner"]
    request.state.tier = info["tier"]
    return info
