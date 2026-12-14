"""어느 서빙 프레임워크에 연결할지 한곳에서 정하는 설정 모듈."""
import os

# 미리 정의해 둔 연결 정보. 필요하면 줄을 더 추가하면 된다.
PRESETS = {
    "vllm":   {"base_url": "http://localhost:8000/v1",
               "model": "Qwen/Qwen2.5-1.5B-Instruct",
               "api_key": "dummy"},
    "ollama": {"base_url": "http://localhost:11434/v1",
               "model": "qwen2.5:1.5b",
               "api_key": "ollama"},
    "tgi":    {"base_url": "http://localhost:8080/v1",
               "model": "tgi",
               "api_key": "dummy"},
}

def load() -> dict:
    name = os.environ.get("LLM_BACKEND", "ollama").lower()
    if name not in PRESETS:
        raise SystemExit(f"모르는 백엔드이다: {name} "
                         f"(가능: {', '.join(PRESETS)})")
    conf = dict(PRESETS[name])
    conf["name"] = name
    # 환경 변수로 하나하나 덮어쓸 수도 있게 해 둔다.
    conf["base_url"] = os.environ.get("LLM_BASE_URL", conf["base_url"])
    conf["model"] = os.environ.get("LLM_MODEL", conf["model"])
    return conf

if __name__ == "__main__":
    for key, value in load().items():
        print(f"{key:>10} : {value}")
