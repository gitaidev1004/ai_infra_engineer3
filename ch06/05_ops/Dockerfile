# 이미지 추론 API(6.2절)를 담는 컨테이너
FROM nvidia/cuda:12.4.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.13 python3.13-venv python3-pip curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*      # 같은 RUN 안에서 지워야 층이 작다
ENV VENV=/opt/venv
RUN python3.13 -m venv $VENV
ENV PATH="$VENV/bin:$PATH"
# 패키지를 코드보다 먼저 설치해야 층이 다시 만들어지지 않는다
COPY ch06/01_env/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /srv
COPY ch06/02_image/app /srv/app
COPY ch06/02_image/web /srv/web
ENV TORCH_HOME=/models/torch
RUN useradd -m -u 10001 serving && mkdir -p /models \
    && chown -R serving:serving /srv /models
USER serving
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -f http://127.0.0.1:8100/healthz || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", \
     "--port", "8100", "--app-dir", "app"]
