"""부하 테스트 실습용 가짜 LLM 서버.
실제 GPU 없이도 '토큰을 조금씩 흘려보내는' 추론 서버의 움직임을 흉내 낸다."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST, PORT = "127.0.0.1", 8900

# 동시에 GPU를 쓸 수 있는 자리 수. 이 수를 넘는 요청은 줄을 서서 기다린다.
SLOTS = 2
PREFILL_SEC = 0.30        # 첫 토큰이 나오기까지 걸리는 시간(프리필)
DECODE_SEC = 0.012        # 토큰 한 개를 만드는 데 걸리는 시간(디코드)

_slot = threading.Semaphore(SLOTS)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"      # 응답이 끝나면 연결을 닫는다

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        want = int(body.get("max_tokens", 64))

        with _slot:                     # 빈 자리가 생길 때까지 기다린다
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            time.sleep(PREFILL_SEC)     # 프리필: 질문을 한꺼번에 읽는 구간
            for i in range(want):
                time.sleep(DECODE_SEC)  # 디코드: 토큰을 한 개씩 만드는 구간
                self.wfile.write(b"data: {\"t\": %d}\n\n" % i)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    def log_message(self, *args):       # 접속 로그를 찍지 않는다
        pass


if __name__ == "__main__":
    if len(sys.argv) > 1:               # 자리 수를 명령줄에서 바꿀 수 있다
        SLOTS = int(sys.argv[1])
        _slot = threading.Semaphore(SLOTS)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"가짜 LLM 서버 시작: http://{HOST}:{PORT}  "
          f"동시 처리 자리 {SLOTS}개")
    server.serve_forever()
