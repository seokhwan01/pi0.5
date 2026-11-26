# Pi0.5 LIBERO-10 준비와 순차 학습

Pi0.5 기본 체크포인트에서 시작해 LIBERO-10의 태스크를 하나씩 학습합니다. DualGPM으로 SigLIP attention의 K/V LoRA A를 설정하고 고정합니다. 기존 Pi0.5 action loss로 현재 태스크의 LoRA B만 학습합니다. 태스크마다 누적된 모델을 표준 OpenPI PyTorch 체크포인트로 저장하고, 다음 태스크에 사용할 DualGPM 상태도 함께 저장합니다.

## 1. 서버 환경 준비

서버에서 저장소 루트로 이동한 뒤 아래 명령을 실행합니다. 학습 스크립트는 bfloat16을 지원하는 CUDA GPU 한 장을 사용합니다. `--link-mode copy`를 쓰면 Transformers 패치를 프로젝트 가상환경에만 적용할 수 있습니다.

```bash
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --link-mode copy
cp -r src/openpi/models_pytorch/transformers_replace/. .venv/lib/python3.11/site-packages/transformers/
uv run --no-sync scripts/train_libero10_keeplora.py --check-environment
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
uv run --no-sync scripts/prepare_libero10.py \
  --data-root data/openpi_libero --output data/libero10_plan
```

## 4. 비전 InfLoRA 실행 점검

두 태스크에서 각각 2스텝씩 실행해 첫 태스크 학습과 두 번째 태스크에서 DualGPM 기저를 불러오는 흐름을 확인합니다. 이 단계의 스텝 수는 실행 점검용입니다.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/train_libero10_keeplora.py \
  --method inflora \
  --plan data/libero10_plan/plan.json --base-weights checkpoints/pi05_base_pytorch \
  --output checkpoints/libero10_smoke --stop-after-tasks 2 --steps-per-task 2 --stat-batches 2
```

## 5. 비전 InfLoRA 전체 학습과 재시작

본 학습은 별도 출력 폴더를 사용합니다. 아래 명령은 벤치마크 기본 순서로 10개 태스크를 학습합니다. 기본 LoRA rank는 10입니다. 새 KeepLoRA 실행은 SeqLoRA와 같은 학습률 스케줄을 사용합니다. 각 태스크에서 1,000스텝 동안 최대 학습률 `2.5e-5`까지 올리고, 30,000스텝을 기준으로 `2.5e-6`까지 코사인 감쇠합니다. 기존 실행을 `--resume`으로 재개하면 당시 스케줄을 사용합니다. 태스크당 스텝 수와 배치 크기는 서버 자원과 rollout 결과를 보고 조절합니다.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/train_libero10_keeplora.py \
  --method inflora \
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

데스크톱에서 평가 중인 모습을 보려면 평가 명령에 `--args.live-preview`를 붙입니다. 왼쪽에는 바깥 카메라, 오른쪽에는 손목 카메라가 나옵니다. 창을 닫거나 Q 또는 Esc를 눌러도 평가와 MP4 저장은 계속됩니다.

## 7. VLA 지속 학습 결과표 만들기

`pi05_base`에서 시작해서 LIBERO-10 태스크를 순서대로 하나씩 학습합니다. 코드에서는 태스크 ID가 0부터 시작합니다. 기본 순서에서 1번째 태스크를 마친 `task_00` 체크포인트는 ID 0을, 두 번째 `task_01`은 ID 0과 1을 평가합니다. 마지막 `task_09`는 ID 0부터 9까지 평가합니다.

각 단계에서 그때의 누적 체크포인트 **하나**를 서버에 올리고, `completed.json`의 `seen_suite_task_ids`만 평가합니다. 평가 결과를 같은 폴더의 `task_00.json`, `task_01.json`, …, `task_09.json`으로 모읍니다. 파일 이름의 번호는 태스크 ID가 아니라 **학습 단계 번호**입니다. 표의 각 칸은 해당 체크포인트에서 해당 태스크를 실행한 성공률입니다.

태스크마다 동일한 50개 초기 상태와 평가 시드를 사용합니다. 전체 실험에는 55개 평가 조합이 있어 총 2,750번의 rollout을 실행합니다. 영상 없이 결과만 모으려면 평가 명령에 `--args.no-save-videos`를 추가합니다. 첫 두 단계만 짧게 확인하는 경우에는 별도 결과 폴더에 저장합니다.

저장소 루트에서 결과를 집계합니다.

```bash
uv run --no-sync scripts/summarize_libero10_cl.py \
  --plan data/libero10_plan/plan.json \
  --results-dir data/libero10_eval --method 'Pi0.5 + Vision InfLoRA'
```

결과 폴더에 `success_matrix.csv`와 `summary.md`가 생성됩니다. 기본 집계는 10단계가 모두 있어야 하며, 첫 두 단계 결과를 점검할 때는 `--stages 2`를 붙입니다.

| 지표 | 의미 |
|---|---|
| FWT ↑ | 각 태스크를 막 배웠을 때 기록한 성공률의 평균 |
| NBT ↓ | 각 태스크를 막 배웠을 때에 비해 이후 단계들에서 성공률이 얼마나 떨어졌는지 태스크별로 평균 |
| AUC ↑ | 태스크를 처음 배운 단계부터 마지막 단계까지의 성공률을 태스크별로 평균한 뒤 다시 평균 |
| Final SR (%) ↑ | 마지막 체크포인트에서 평가한 전체 태스크 평균 성공률 |

이 지표는 [OrthoSkillVLA 논문](https://arxiv.org/abs/2608.19589)의 단계 종료 기준을 따릅니다. LIBERO 원 논문의 FWT를 재현하려면 각 태스크의 학습 도중 체크포인트에서도 평가해야 합니다. 다른 학습 방법과 비교할 때는 초기 모델, 학습 시연, 태스크 순서, 정규화, 학습량과 평가 설정을 맞춥니다. 적용하는 LoRA 위치가 같으면 위치 차이의 영향을 줄일 수 있습니다.

## 8. 일반 Pi0.5 LoRA로 10,000스텝씩 순차 학습

기존 `pi05_droid_finetune`의 학습 범위를 유지한 JAX 기준선입니다. Gemma 2B의 attention·FFN에는 rank 16, Action Expert의 attention·FFN에는 rank 32 LoRA를 적용해 A와 B를 모두 학습합니다. SigLIP과 행동 입출력·시간 처리 레이어는 전체 파인튜닝합니다. 데이터 입출력은 `pi05_libero`의 설정을 사용합니다.

이미 준비한 `data/libero10_plan/plan.json`을 재사용합니다. 시작 모델은 `pi05_base`의 JAX 체크포인트이며, 이전에 PyTorch 변환을 위해 다운로드했다면 같은 캐시의 JAX 원본을 사용합니다. 태스크마다 현재 태스크의 시연으로만 10,000스텝을 학습합니다. 직전 단계의 모델 가중치와 LoRA를 이어받고 옵티마이저는 태스크마다 새로 시작합니다. 정규화는 학습 계획에 저장된 첫 태스크 통계로 고정합니다.

서버 저장소 루트에서 실행합니다. GPU 번호는 자신에게 배정된 번호로 바꿉니다.

```bash
CUDA_VISIBLE_DEVICES=7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run --no-sync scripts/train_libero10_lora.py \
  --plan data/libero10_plan/plan.json --exp-name seq_lora_10k \
  --steps-per-task 10000 --batch-size 1
```

첫 두 태스크에서 시작과 이어받기만 확인하려면 별도 실험 이름(예: `seq_lora_smoke`)으로 `--stop-after-tasks 2 --steps-per-task 2`를 사용합니다. 같은 실험에서 학습을 이어갈 때는 기존 명령에 `--resume`을 붙입니다. SigLIP 전체도 학습하므로 A5000 24GB에서 메모리가 충분한지는 이 테스트로 확인합니다.

훈련 loss, gradient norm, parameter norm은 태스크 폴더의 `metrics.jsonl`에 로그 주기(기본 100스텝)마다 저장됩니다. `step`은 해당 태스크에서 완료한 업데이트 수입니다. W&B에도 기록하려면 서버에서 `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`를 설정한 뒤 학습 명령에 `--wandb-enabled`를 붙입니다. 이미 학습 중이라면 저장이 끝난 체크포인트에서 `--resume --wandb-enabled`로 이어갈 수 있습니다. 재시작하기 전 loss는 W&B에 소급해서 올라가지 않습니다.

기본 순서에서 첫 태스크의 완성된 체크포인트는 `checkpoints/pi05_libero_seq_lora/seq_lora_10k/task_00/9999`입니다. `9999`는 0부터 센 마지막 업데이트 번호이며 10,000스텝을 마친 상태입니다. 각 태스크 폴더에 학습 상태와 평가용 가중치가 함께 저장됩니다.

평가할 때는 해당 단계의 JAX 체크포인트를 아래처럼 올립니다.

```bash
CUDA_VISIBLE_DEVICES=7 uv run --no-sync scripts/serve_policy.py --env LIBERO --port 8000 \
  policy:checkpoint --policy.config pi05_libero_seq_lora \
  --policy.dir checkpoints/pi05_libero_seq_lora/seq_lora_10k/task_00/9999
```

시뮬레이터 터미널에서 첫 단계 결과를 저장합니다.

```bash
MUJOCO_GL=egl python examples/libero/main.py --args.host 127.0.0.1 \
  --args.task-suite-name libero_10 --args.task-ids 0 --args.num-trials-per-task 50 \
  --args.no-save-videos --args.results-path data/libero10_seq_lora_eval/task_00.json
```

이후 단계는 서버의 체크포인트를 `task_01/9999`부터 `task_09/9999`까지 바꿉니다. 각 단계의 `completed.json`에서 `seen_suite_task_ids`를 읽고, 평가 대상과 결과 파일 번호를 맞춥니다. 10단계가 끝나면 같은 집계기로 표를 만듭니다.

```bash
uv run --no-sync scripts/summarize_libero10_cl.py \
  --plan data/libero10_plan/plan.json --results-dir data/libero10_seq_lora_eval \
  --method 'Pi0.5 + SeqLoRA'
```
