"""디스크의 쓰기·읽기 속도를 간단히 측정하는 프로그램."""
import os
import time

TEST_FILE = "speed_test.bin"
CHUNK = 8 * 1024 * 1024        # 한 번에 다룰 크기 8MB
TOTAL_MB = 512                 # 시험에 쓸 전체 크기 512MB


def write_test() -> float:
    """파일을 쓰면서 걸린 시간을 재고 속도(MB/s)를 돌려준다."""
    block = b"0" * CHUNK       # 0으로 채운 8MB 덩어리
    count = TOTAL_MB * 1024 * 1024 // CHUNK

    start = time.perf_counter()
    with open(TEST_FILE, "wb") as f:
        for _ in range(count):
            f.write(block)
        f.flush()
        os.fsync(f.fileno())   # 운영체제 버퍼까지 실제로 기록
    elapsed = time.perf_counter() - start

    return TOTAL_MB / elapsed


def read_test() -> float:
    """파일을 읽으면서 걸린 시간을 재고 속도(MB/s)를 돌려준다."""
    start = time.perf_counter()
    with open(TEST_FILE, "rb") as f:
        while f.read(CHUNK):
            pass
    elapsed = time.perf_counter() - start

    return TOTAL_MB / elapsed


def main() -> None:
    """쓰기와 읽기 속도를 차례로 측정하고 결과를 출력한다."""
    print("%d MB 파일로 시험합니다 ..." % TOTAL_MB)

    write_speed = write_test()
    read_speed = read_test()

    print("쓰기 속도 : %7.1f MB/s" % write_speed)
    print("읽기 속도 : %7.1f MB/s" % read_speed)

    # 16GB 모델을 읽는 데 걸릴 시간을 어림한다.
    seconds = 16 * 1024 / read_speed
    print("16GB 모델 적재 예상 시간 : %.1f 초" % seconds)

    os.remove(TEST_FILE)       # 시험용 파일을 지운다


if __name__ == "__main__":
    main()
