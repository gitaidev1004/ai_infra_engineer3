# GPU 및 LLM 서빙 인프라 구축과 최적화 (VOL.3) — 실습 소스코드

이 압축 파일은 교재에 수록된 소스코드를 교재와 동일한 경로로 담고 있습니다.

## 실행 환경

- 운영체제: 윈도우 10 / 윈도우 11
- 편집기: Visual Studio Code
- 파이썬: 3.13.x

## 사용 방법

1. 압축을 풀어 원하는 폴더(예: `D:\ai_infra`)에 둡니다.
2. VS Code에서 `파일 > 폴더 열기`로 그 폴더를 엽니다.
3. 교재에 적힌 터미널 명령을 그대로 입력해 실행합니다.

## 수록 파일 목록

| 경로 | 줄 수 |
|---|---|
| `ch01/03_monitor/gpu_status.py` | 59 |
| `ch01/04_cuda/check_cuda.py` | 67 |
| `ch01/05_design/vram_calc.py` | 74 |
| `ch01/05_design/multi_gpu.py` | 52 |
| `ch01/05_design/disk_speed.py` | 55 |
| `ch02/01_pytorch/check_torch.py` | 21 |
| `ch02/01_pytorch/tensor_ops.py` | 30 |
| `ch02/01_pytorch/device_util.py` | 41 |
| `ch02/01_pytorch/cuda_doctor.py` | 37 |
| `ch02/01_pytorch/gpu_memory.py` | 37 |
| `ch02/02_inference/mode_check.py` | 16 |
| `ch02/02_inference/model_def.py` | 60 |
| `ch02/02_inference/loader.py` | 41 |
| `ch02/02_inference/batch_infer.py` | 41 |
| `ch02/02_inference/predict.py` | 45 |
| `ch02/03_vision/load_cnn.py` | 35 |
| `ch02/03_vision/load_detector.py` | 32 |
| `ch02/03_vision/preprocess.py` | 38 |
| `ch02/03_vision/classify.py` | 49 |
| `ch02/03_vision/detect.py` | 79 |
| `ch02/04_memory/mem_report.py` | 52 |
| `ch02/04_memory/leak_demo.py` | 34 |
| `ch02/04_memory/find_batch.py` | 63 |
| `ch02/04_memory/infer_mode.py` | 55 |
| `ch02/04_memory/release_model.py` | 52 |
| `ch02/05_artifact/save_model.py` | 48 |
| `ch02/05_artifact/sd_tools.py` | 28 |
| `ch02/05_artifact/safe_load.py` | 49 |
| `ch02/05_artifact/registry.py` | 58 |
| `ch02/05_artifact/store_cli.py` | 63 |
| `ch03/01_structure/config_sample.json` | 11 |
| `ch03/02_inference/mini_tokenizer.py` | 60 |
| `ch03/02_inference/hf_tokenizer.py` | 25 |
| `ch03/02_inference/token_estimate.py` | 33 |
| `ch03/02_inference/decode_loop.py` | 46 |
| `ch03/03_memory/kv_growth.py` | 39 |
| `ch03/03_memory/model_memory.py` | 60 |
| `ch03/04_huggingface/count_tokens.py` | 28 |
| `ch03/04_huggingface/run_model.py` | 37 |
| `ch03/04_huggingface/save_local.py` | 31 |
| `ch03/04_huggingface/run_local.py` | 26 |
| `ch03/05_performance/perf_calc.py` | 46 |
| `ch04/01_arch/async_demo.py` | 22 |
| `ch04/01_arch/batch_queue.py` | 48 |
| `ch04/02_fastapi/hello_serve.py` | 14 |
| `ch04/02_fastapi/schemas.py` | 26 |
| `ch04/02_fastapi/fake_model.py` | 27 |
| `ch04/02_fastapi/serve_app.py` | 41 |
| `ch04/02_fastapi/load_test.py` | 22 |
| `ch04/02_fastapi/stream_app.py` | 28 |
| `ch04/02_fastapi/stream_client.py` | 26 |
| `ch04/03_frameworks/backend_config.py` | 31 |
| `ch04/04_vllm/chat_client.py` | 31 |
| `ch04/04_vllm/stream_chat.py` | 38 |
| `ch04/04_vllm/gateway.py` | 62 |
| `ch04/05_ops/auth.py` | 35 |
| `ch04/05_ops/limits.py` | 33 |
| `ch04/05_ops/ratelimit.py` | 48 |
| `ch04/05_ops/app_ratelimit.py` | 14 |
| `ch04/05_ops/access_log.py` | 37 |
| `ch04/05_ops/app_full.py` | 27 |
| `ch04/05_ops/errors.py` | 43 |
| `ch05/01_gpu/gpu_log.py` | 49 |
| `ch05/01_gpu/gpu_chart.py` | 61 |
| `ch05/02_infer/batching_sim.py` | 64 |
| `ch05/02_infer/block_alloc.py` | 56 |
| `ch05/02_infer/kv_cache_calc.py` | 52 |
| `ch05/02_infer/prefix_cache.py` | 57 |
| `ch05/03_quant/model_size.py` | 53 |
| `ch05/04_parallel/parallel_plan.py` | 55 |
| `ch05/05_loadtest/mock_llm_server.py` | 51 |
| `ch05/05_loadtest/loadtest.py` | 89 |
| `ch05/05_loadtest/latency_report.py` | 41 |
| `ch05/05_loadtest/sweep.py` | 39 |
| `ch05/05_loadtest/compare.py` | 60 |
| `ch06/01_env/env_check.py` | 41 |
| `ch06/01_env/requirements.txt` | 15 |
| `ch06/01_env/gpu_env.py` | 35 |
| `ch06/01_env/gpu_report.py` | 42 |
| `ch06/02_image/app/cnn_model.py` | 33 |
| `ch06/02_image/app/yolo_model.py` | 31 |
| `ch06/02_image/app/preprocess.py` | 38 |
| `ch06/02_image/app/schemas.py` | 24 |
| `ch06/02_image/app/main.py` | 49 |
| `ch06/02_image/web/index.html` | 27 |
| `ch06/03_llm/model_plan.py` | 38 |
| `ch06/03_llm/download_model.py` | 29 |
| `ch06/03_llm/serve_vllm.sh` | 23 |
| `ch06/03_llm/app/llm_gateway.py` | 67 |
| `ch06/03_llm/web/chat.html` | 41 |
| `ch06/03_llm/call_example.py` | 17 |
| `ch06/04_perf/gpu_monitor.py` | 45 |
| `ch06/04_perf/bench_llm.py` | 56 |
| `ch06/04_perf/sweep_tokens.py` | 16 |
| `ch06/04_perf/loadtest.py` | 49 |
| `ch06/04_perf/perf_report.py` | 64 |
| `ch06/05_ops/Dockerfile` | 26 |
| `ch06/05_ops/Dockerfile.llm` | 17 |
| `ch06/05_ops/docker-compose.yml` | 23 |
| `ch06/05_ops/k8s/image-serving.yaml` | 44 |
| `ch06/05_ops/k8s/gpu-quota.yaml` | 22 |
| `ch06/05_ops/ops_check.py` | 50 |
