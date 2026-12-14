"""모델 저장소를 터미널에서 다루는 간단한 명령 도구."""
import sys

import torch

import registry
from safe_load import load_weights
from save_model import TinyNet

NAME = "tinynet"

def cmd_publish(version: str, note: str) -> None:
    """새 버전을 저장소에 올린다."""
    model = TinyNet().eval()   # 실제로는 학습이 끝난 모델을 쓴다
    folder = registry.save_version(model, NAME, version, note=note)
    meta = registry.read_meta(NAME, version)
    print(f"[등록] {folder}")
    print(f"  지문 {meta['sha256'][:16]}... / {meta['mb']} MB")

def cmd_list() -> None:
    """저장된 버전을 모두 보여 준다. 현재 버전에 화살표를 붙인다."""
    current = registry.get_current(NAME)
    for version in registry.list_versions(NAME):
        meta = registry.read_meta(NAME, version)
        mark = "->" if version == current else "  "
        print(f"{mark} {version:<10}{meta['saved_at']:<22}{meta['note']}")
    print("현재 운영 버전 :", current)

def cmd_switch(version: str) -> None:
    """운영 버전을 바꾼다. 바꾸기 전에 파일을 검증한다."""
    if not registry.verify(NAME, version):
        print(f"[중단] {version} 파일의 지문이 맞지 않는다.")
        return
    before = registry.get_current(NAME)
    registry.set_current(NAME, version)
    print(f"[전환] {before} -> {version}")

def cmd_load() -> None:
    """현재 운영 버전을 읽어 추론까지 해 본다."""
    version = registry.get_current(NAME)
    if version is None:
        print("운영 버전이 없다. switch 명령을 먼저 쓴다.")
        return
    path = registry.version_dir(NAME, version) / registry.MODEL_FILE
    with torch.inference_mode():
        out = load_weights(path, TinyNet())(torch.randn(1, 16))
    print(f"  버전 {version} 로 추론 성공. 출력 {tuple(out.shape)}")

def main() -> None:
    args = sys.argv[1:]
    command = args[0] if args else "list"
    if command == "publish":
        cmd_publish(args[1] if len(args) > 1 else "v1.0.0",
                    args[2] if len(args) > 2 else "설명 없음")
    elif command == "switch":
        cmd_switch(args[1])
    elif command == "load":
        cmd_load()
    else:
        cmd_list()

if __name__ == "__main__":
    main()
