"""GPU 서빙 서버를 만들기 전에 기본 환경을 점검하는 프로그램."""
import platform, shutil, subprocess, sys
CHECKS = []
def record(name, ok, detail):
    CHECKS.append((name, ok, detail))
def check_basic():   # 파이썬·커널·메모리·디스크·도구를 차례로 본다
    v = sys.version_info
    record("파이썬 3.13 이상", (v.major, v.minor) >= (3, 13),
           f"{v.major}.{v.minor}.{v.micro}")
    record("리눅스(WSL2) 커널", platform.system() == "Linux",
           f"{platform.system()} {platform.release()}")
    with open("/proc/meminfo", encoding="utf-8") as f:
        gb = round(int(f.readline().split()[1]) / 1024 ** 2, 1)
    record("메모리 16GB 이상", gb >= 16, f"{gb} GB")
    free = round(shutil.disk_usage("/").free / 1024 ** 3, 1)
    record("디스크 여유 60GB 이상", free >= 60, f"{free} GB")
    for cmd in ("git", "docker"):
        path = shutil.which(cmd)
        record(f"{cmd} 설치", path is not None, path or "설치되지 않음")
def check_gpu():   # nvidia-smi를 불러 GPU가 보이는지 확인한다
    if shutil.which("nvidia-smi") is None:
        record("GPU 인식", False, "nvidia-smi 없음 — CPU 모드로 진행한다")
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        record("GPU 인식", True, out.stdout.strip().splitlines()[0])
    except (OSError, IndexError, subprocess.TimeoutExpired):
        record("GPU 인식", False, "nvidia-smi 실행 실패")
def main():
    check_basic(); check_gpu()
    print("=" * 62 + "\n GPU 서빙 서버 환경 점검\n" + "=" * 62)
    for name, ok, detail in CHECKS:
        print(f" {'[ 통과 ]' if ok else '[ 확인 ]'} {name:<22} {detail}")
    failed = [n for n, ok, _ in CHECKS if not ok]
    print(f" 전체 {len(CHECKS)}개 중 통과 {len(CHECKS) - len(failed)}개")
    if failed:
        print(" 확인이 필요한 항목:", ", ".join(failed))
    return 1 if failed else 0
sys.exit(main()) if __name__ == "__main__" else None
