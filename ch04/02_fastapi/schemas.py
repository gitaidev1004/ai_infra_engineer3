"""서빙 API가 주고받는 데이터의 모양(스키마)을 모아 둔 모듈."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

class GenerateIn(BaseModel):

    prompt: str = Field(min_length=1, max_length=2000,
                        description="모델에게 줄 질문")
    max_tokens: int = Field(default=32, ge=1, le=256,
                            description="만들어 낼 최대 토큰 수")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0,
                               description="답의 다양성. 0이면 늘 같은 답")

class GenerateOut(BaseModel):

    model: str
    text: str
    usage: dict
    elapsed_ms: int
    created_at: datetime = Field(default_factory=datetime.now)

class HealthOut(BaseModel):
    status: Literal["ok", "loading"] = "ok"
    model_ready: bool = False
