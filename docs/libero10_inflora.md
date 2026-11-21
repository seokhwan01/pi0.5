# Pi0.5 비전 InfLoRA로 LIBERO-10 순차 학습하기

Pi0.5 기본 체크포인트에서 시작해 LIBERO-10의 태스크를 하나씩 학습합니다. DualGPM으로 SigLIP attention의 K/V LoRA A를 설정하고 고정합니다. 기존 Pi0.5 action loss로 현재 태스크의 LoRA B만 학습합니다. 태스크마다 누적된 모델을 표준 OpenPI PyTorch 체크포인트로 저장하고, 다음 태스크에 사용할 DualGPM 상태도 함께 저장합니다.

## 1. 서버 환경 준비

서버에서 저장소 루트로 이동한 뒤 아래 명령을 실행합니다. 학습 스크립트는 bfloat16을 지원하는 CUDA GPU 한 장을 사용합니다. `--link-mode copy`를 쓰면 Transformers 패치를 프로젝트 가상환경에만 적용할 수 있습니다.

```bash
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --link-mode copy
cp -r src/openpi/models_pytorch/transformers_replace/. .venv/lib/python3.11/site-packages/transformers/
uv run --no-sync scripts/train_libero10_inflora.py --check-environment
```

환경 점검 출력에서 `cuda`, `bfloat16`, `transformers_replace`가 모두 `true`인지 확인합니다.

## 2. Pi0.5 기본 체크포인트 준비

학습 시작점으로 `pi05_base`를 사용합니다. 공개된 `pi05_libero` 가중치는 이미 LIBERO로 학습된 모델입니다. 아래 명령의 `--config_name pi05_libero`는 변환에 사용할 모델 설정 이름이며, 다운로드하는 가중치는 `pi05_base`입니다. 이미 변환된 Pi0.5 기본 체크포인트가 있다면 변환을 건너뛰고, 학습 명령의 `--base-weights`에 해당 경로를 지정합니다.

```bash
PI05_BASE_JAX="$(JAX_PLATFORMS=cpu uv run --no-sync python -c 'from openpi.shared.download import maybe_download; print(maybe_download("gs://openpi-assets/checkpoints/pi05_base"))')"
JAX_PLATFORMS=cpu uv run --no-sync examples/convert_jax_model_to_pytorch.py \
  --checkpoint_dir "$PI05_BASE_JAX" --config_name pi05_libero \
  --output_path checkpoints/pi05_base_pytorch
```

## 3. LIBERO-10 데이터 준비

[OpenPI의 LeRobot 데이터셋](https://huggingface.co/datasets/physical-intelligence/libero)에는 LIBERO의 네 가지 태스크 모음이 들어 있습니다. 전처리 스크립트는 공식 LIBERO-10 태스크 이름을 데이터셋에 매칭해 해당 프레임만 선택합니다. 이미지를 읽지 않고 첫 태스크의 상태와 행동 값에서 정규화 통계를 계산하며, 이후 태스크에도 같은 값을 사용합니다. 같은 형식의 로컬 데이터가 있다면 다운로드를 건너뛰고 `--data-root`에 해당 경로를 지정합니다.

```bash
uv run --no-sync huggingface-cli download physical-intelligence/libero \
  --repo-type dataset --local-dir data/openpi_libero
uv run --no-sync scripts/prepare_libero10_inflora.py \
  --data-root data/openpi_libero --output data/libero10_plan
```

## 4. 두 태스크로 실행 점검

두 태스크에서 각각 2스텝씩 실행해 첫 태스크 학습과 두 번째 태스크에서 DualGPM 기저를 불러오는 흐름을 확인합니다. 이 단계의 스텝 수는 실행 점검용입니다.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/train_libero10_inflora.py \
  --plan data/libero10_plan/plan.json --base-weights checkpoints/pi05_base_pytorch \
  --output checkpoints/libero10_smoke --stop-after-tasks 2 --steps-per-task 2 --stat-batches 2
```

## 5. 전체 학습과 재시작

본 학습은 별도 출력 폴더를 사용합니다. 아래 명령은 벤치마크 기본 순서로 10개 태스크를 학습합니다. 기본 LoRA rank는 10이고, 학습률은 `5e-4`입니다. 태스크당 스텝 수와 배치 크기는 서버 자원과 rollout 결과를 보고 조절합니다.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/train_libero10_inflora.py \
  --plan data/libero10_plan/plan.json --base-weights checkpoints/pi05_base_pytorch \
  --output checkpoints/libero10_inflora --steps-per-task 5000 --batch-size 1
```

- 중단된 학습은 같은 명령에 `--resume`을 추가해 이어서 실행합니다.
- 태스크마다 학습을 멈추고 평가하려면 처음에는 `--stop-after-tasks 1`을 붙입니다. 이후 `--resume`을 붙이고 이 값을 2, 3, …, 10으로 늘립니다.
- B는 float32로 학습합니다. 태스크가 끝나면 K/V 업데이트를 bfloat16 모델 가중치에 합쳐 저장합니다. 10개 태스크를 마치면 전체 모델 체크포인트가 10개 생기므로 디스크 공간을 확보합니다.

## 6. 시뮬레이터에서 평가

평가할 단계의 체크포인트를 정책 서버에서 엽니다. 예를 들어 `task_01`은 두 번째 태스크까지 학습한 누적 모델입니다.

```bash
JAX_PLATFORMS=cpu uv run --no-sync scripts/serve_policy.py --env LIBERO --port 8000 \
  policy:checkpoint --policy.config pi05_libero \
  --policy.dir checkpoints/libero10_inflora/task_01
```

별도 터미널에서 [LIBERO 시뮬레이터 설정 안내](../examples/libero/README.md)에 따라 실행 환경을 준비합니다. 체크포인트 폴더의 `completed.json`에서 `seen_suite_task_ids`를 확인해 `--args.task-ids`에 넣습니다. 기본 순서에서 두 번째 체크포인트를 평가할 때는 0과 1입니다.

```bash
MUJOCO_GL=egl python examples/libero/main.py --args.host 127.0.0.1 \
  --args.task-suite-name libero_10 --args.task-ids 0 1 --args.num-trials-per-task 50 \
  --args.results-path data/libero10_eval/task_01.json --args.video-out-path data/libero10_eval/videos_01
```

모든 단계에서 같은 평가 시드와 rollout 횟수를 사용합니다. JSON에 기록된 태스크별 성공률을 단계별로 비교하면, 새 태스크를 배운 뒤 이전 태스크의 성공률이 얼마나 달라졌는지 확인할 수 있습니다.
