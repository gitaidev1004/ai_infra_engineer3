"""추론 API가 주고받는 자료의 모양을 정해 두는 모듈."""
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
class Latency(BaseModel):
    preprocess_ms: float
    infer_ms: float
    total_ms: float
class ClassItem(BaseModel):
    label: str
    prob: float = Field(ge=0.0, le=1.0)      # 0~1 밖이면 서버가 막는다
class DetectItem(BaseModel):
    label: str
    conf: float = Field(ge=0.0, le=1.0)
    box: List[float] = Field(min_length=4, max_length=4)
class InferResponse(BaseModel):
    task: Literal["classify", "detect"]
    model: str
    device: str
    filename: str
    image_size: List[int]
    top: Optional[List[ClassItem]] = None        # 분류일 때만 채운다
    objects: Optional[List[DetectItem]] = None   # 검출일 때만 채운다
    count: Optional[int] = None
    latency: Latency
