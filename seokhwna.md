# Pi0.5 SeqLoRA로 LIBERO-10 학습·추론·평가하기

서버에서 Pi0.5를 학습하고 정책 서버를 띄웁니다. 로컬에서는 LIBERO 시뮬레이터만 실행하고 성공률과 영상을 저장합니다. 아래 명령은 각각의 컴퓨터에서 OpenPI 저장소 루트로 이동한 뒤 실행합니다.

## 1. 서버에서 학습

처음 한 번만 환경과 데이터를 준비합니다. 이미 `data/libero10_plan/plan.json`이 있으면 데이터 다운로드와 준비를 건너뜁니다.

```bash
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --link-mode copy
uv run --no-sync huggingface-cli download physical-intelligence/libero \
  --repo-type dataset --local-dir data/openpi_libero
uv run --no-sync scripts/prepare_libero10.py \
  --data-root data/openpi_libero --output data/libero10_plan
```

아래 명령은 JAX `pi05_base`에서 시작합니다. 기본 태스크 순서는 0~9이고, 직전 모델을 이어받아 각 태스크의 시연으로 10,000스텝씩 학습합니다. GPU 6·7을 쓰는 예시입니다.

```bash
CUDA_VISIBLE_DEVICES=6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run --no-sync scripts/train_libero10_lora.py \
  --plan data/libero10_plan/plan.json --exp-name seq_lora_10k_dp2 \
  --steps-per-task 10000 --batch-size 2 --fsdp-devices 1
```

GPU 한 장이면 `CUDA_VISIBLE_DEVICES`에 번호 하나를 주고 `--batch-size 1`로 실행합니다. 중단한 실험을 이어갈 때는 같은 명령에 `--resume`을 붙입니다. W&B 기록은 기본으로 켜져 있습니다. 서버에서 W&B에 로그인하고 프로젝트를 지정합니다.

각 단계의 `completed.json`이 생기면 학습이 끝난 것입니다. 해당 태스크 폴더의 `9999/`에 최종 체크포인트, `metrics.jsonl`에 학습 loss가 저장됩니다.

## 2. 서버에서 추론

아래 예시는 0~4번 학습을 마친 `task_04` 모델을 GPU 7에서 8018번 포트로 띄웁니다. 평가하는 동안 이 터미널을 켜둡니다.

```bash
CUDA_VISIBLE_DEVICES=7 uv run --no-sync scripts/serve_policy.py --port 8018 \
  policy:checkpoint --policy.config pi05_libero_seq_lora \
  --policy.dir checkpoints/pi05_libero_seq_lora/seq_lora_10k_dp2/task_04/9999
```

## 3. 로컬에서 시뮬레이터 평가

로컬에 LIBERO 환경이 없으면 한 번만 설치합니다.

```bash
git submodule update --init --recursive
uv venv --python 3.8 examples/libero/.venv
uv pip sync --python examples/libero/.venv/bin/python examples/libero/requirements.txt \
  third_party/libero/requirements.txt packages/openpi-client/pyproject.toml \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
```

로컬 터미널에서 SSH 터널을 열어둡니다. `USER@SERVER`는 평소 SSH에 쓰는 계정과 주소로 바꿉니다.

```bash
ssh -N -L 8018:127.0.0.1:8018 USER@SERVER
```

다른 로컬 터미널의 저장소 루트에서 평가합니다. `task_04` 모델로 0~4번을 각각 5번, 총 25번 시도합니다. 처음 LIBERO 경로를 묻는 메시지가 나오면 `n`을 입력해 저장소 안의 장면 파일을 사용합니다.

```bash
export PYTHONPATH="$PWD/third_party/libero:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/examples/libero/.venv/libero-config"
MUJOCO_GL=egl examples/libero/.venv/bin/python examples/libero/main.py \
  --args.host 127.0.0.1 --args.port 8018 --args.task-suite-name libero_10 \
  --args.task-ids 0 1 2 3 4 --args.num-trials-per-task 5 --args.live-preview \
  --args.results-path data/libero10_seq_lora_eval/task_04.json \
  --args.video-out-path data/libero10_seq_lora_eval/videos_task_04
```

실시간 창 없이 평가하려면 `--args.live-preview`를 뺍니다. 영상은 에피소드마다 `videos_task_04/`에 MP4로 쌓이고, 성공률 JSON은 전체 평가가 끝나면 저장됩니다.

## 4. 지속 학습 결과표 만들기

위 평가에 더해 `task_00` 모델로 0번, `task_01` 모델로 0·1번, `task_02` 모델로 0~2번, `task_03` 모델로 0~3번을 평가합니다. 모델을 바꿀 때마다 서버 체크포인트 경로, `--args.task-ids`, JSON 이름, 영상 폴더를 맞춰 바꿉니다. 태스크당 5회로 통일하면 다섯 단계 합계는 75회입니다.

서버의 `plan.json`을 로컬로 복사한 뒤 JSON 다섯 개를 집계합니다. `/path/to/openpi`는 서버의 저장소 경로로 바꿉니다.

```bash
scp USER@SERVER:/path/to/openpi/data/libero10_plan/plan.json data/libero10_seq_lora_eval/plan.json
python3 scripts/summarize_libero10_cl.py \
  --plan data/libero10_seq_lora_eval/plan.json --results-dir data/libero10_seq_lora_eval \
  --stages 5 --method 'Pi0.5 + SeqLoRA'
```

같은 결과 폴더에 성공률 행렬 `success_matrix.csv`와 FWT·NBT·AUC·Final SR 요약표 `summary.md`가 생깁니다.

## 5. Pi0.5 Base 평가

서버에서 이미 변환한 `pi05_base_pytorch` 가중치와 기존 실험에 쓴 LIBERO 정규화 통계를 평가용 폴더에 연결합니다. 아래 예시는 GPU 6번과 포트 8016을 사용합니다. [변환 안내](docs/libero10_training.md#2-pi05-기본-체크포인트-준비)

```bash
BASE_EVAL=checkpoints/pi05_base_libero_eval
mkdir -p "$BASE_EVAL/assets/physical-intelligence/libero"
if [ ! -e "$BASE_EVAL/model.safetensors" ]; then
  ln -s "$PWD/checkpoints/pi05_base_pytorch/model.safetensors" "$BASE_EVAL/model.safetensors"
fi
cp data/libero10_plan/norm_stats.json "$BASE_EVAL/assets/physical-intelligence/libero/norm_stats.json"

CUDA_VISIBLE_DEVICES=6 JAX_PLATFORMS=cpu uv run --no-sync scripts/serve_policy.py \
  --port 8016 policy:checkpoint --policy.config pi05_libero --policy.dir "$BASE_EVAL"
```

로컬에서 `ssh -N -L 8016:127.0.0.1:8016 USER@SERVER`로 터널을 연 뒤, 3절의 로컬 환경에서 평가합니다. 아래 명령은 태스크 0~4를 각각 5회씩 평가하고 Base 결과와 영상을 별도 폴더에 저장합니다.

```bash
export PYTHONPATH="$PWD/third_party/libero:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/examples/libero/.venv/libero-config"
MUJOCO_GL=egl examples/libero/.venv/bin/python examples/libero/main.py \
  --args.host 127.0.0.1 --args.port 8016 --args.task-suite-name libero_10 \
  --args.task-ids 0 1 2 3 4 --args.num-trials-per-task 5 \
  --args.results-path data/libero10_base_eval/base.json \
  --args.video-out-path data/libero10_base_eval/videos
```
