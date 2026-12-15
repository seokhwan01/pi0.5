# π₀.₅ 멀티모달 DMPEL

학습에 `--dmpel-multimodal`, 평가에 `--policy-config pi05_libero_dmpel_multimodal`을 사용합니다.
기존 지시문 기반 DMPEL은 `--dmpel`과 `pi05_libero_dmpel`을 사용합니다. 두 설정의 체크포인트와 리플레이 파일은 호환되지 않습니다.

기존 멀티모달 설정에서 Gemma 두 모델의 Q·V 전용 LoRA를 교체했습니다. 이전 Q·V 전용 체크포인트와 리플레이 파일은 새 구조와 호환되지 않습니다. 새 실험 이름으로 `pi05_base`부터 학습합니다.

## LIBERO-10 학습

ER과 같은 LIBERO-10 계획의 첫 다섯 태스크(5, 8, 7, 0, 1)를 학습하는 예시입니다. 태스크 순서와 정규화는 계획 파일에서 읽습니다.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
  uv run --no-sync python scripts/train_libero10_lora.py \
  --dmpel-multimodal \
  --plan data/libero10_paper_order_quantile_plan/plan.json \
  --exp-name dmpel_mm_attn_ffn_libero10_58701_b32_seed42 \
  --stop-after-tasks 5 --steps-per-task 10000 \
  --batch-size 32 --fsdp-devices 1 --seed 42
```

전역 배치 32는 GPU 네 장에서 각각 8개입니다. 같은 실험을 재개할 때는 기존 명령에 `--resume`을 추가합니다.
태스크마다 현재 태스크의 시연으로 π₀.₅의 flow matching 손실을 최적화합니다. 사전학습 가중치, Time MLP와 이전 LoRA는 고정합니다. 새 태스크의 LoRA A는 이전 A와 직교하도록 초기화하고 B는 0으로 초기화합니다.

| 라우터 출력 순서 | 대상 | rank |
| --- | --- | --- |
| 0 | SigLIP 13~26번 블록 Q·V (0부터 시작) | 8 |
| 1 | Gemma 2B 전체 18층 Q·K·V·O 및 FFN gate·up·down | 16 |
| 2 | Action Expert 전체 18층 Q·K·V·O 및 FFN gate·up·down | 32 |
| 3 | 액션 입력·출력 투영층 각각의 LoRA | 16 |

라우터는 매 관측에서 지시문 토큰 임베딩 평균, 기본·손목 카메라의 동결된 SigLIP 특징, 정규화된 로봇 상태를 받습니다. 카메라별 패치 평균을 쓰고, 정책 경로에서는 12번 블록의 출력을 재사용합니다. 각 그룹이 독립적으로 최대 3개 Expert를 선택합니다. 정책 학습 중에만 계수에 0.15 드롭아웃을 적용합니다.

## ER과 비교하는 기준

두 실험 모두 동일한 `pi05_base`, 태스크 순서와 정규화, 태스크당 10,000스텝, 학습 seed 42, 평가 seed 7을 사용합니다. Gemma와 Action Expert의 LoRA 위치와 rank, Flow Matching 손실, 정책 학습용 AdamW와 학습률 스케줄도 같습니다. K·V 및 gate·up은 각각 하나의 텐서에 묶여 있습니다.

- `--batch-size 32`로 맞추면 두 실험 모두 매 업데이트에 현재 태스크 샘플 32개를 사용합니다. ER은 두 번째 태스크부터 이전 샘플 32개를 더해 총 64개를 사용합니다. DMPEL은 현재 샘플 32개로 학습하고 태스크 종료 후 별도로 라우터를 학습합니다. 따라서 전체 학습 연산량은 다릅니다.
- ER은 같은 LoRA를 계속 갱신하고 SigLIP, 액션 입출력 투영층과 Time MLP 전체를 학습합니다. DMPEL은 기존 가중치와 이전 Expert를 고정하고 새 LoRA와 라우터를 학습합니다. 두 실험의 성공률 차이에는 리플레이 방식과 학습 가능한 파라미터의 차이가 모두 포함됩니다.
- 각 태스크에 대해 해당 태스크의 정규화 통계, 같은 초기 상태와 같은 평가 횟수를 사용합니다. 태스크 학습 직후와 마지막 체크포인트의 성공률을 함께 비교합니다.

## 리플레이 파일

각 태스크가 끝나면 학습 인덱스 전체를 증강 없이 한 번 순회합니다. 원본 이미지와 행동을 제외한 아래 두 배열을 같은 관측 순서로 `task_XX/dmpel_coefficients.npz`에 저장합니다.

- `query[N, 4360]`은 지시문 2048차원, 두 카메라 각 1152차원, 로봇 상태 8차원을 순서대로 결합한 값입니다.
- `coefficients[N, 4, E]`는 리플레이 직전 라우터가 출력한 그룹별 계수입니다. E는 해당 단계까지의 Expert 수입니다. 선택되지 않은 항목은 0입니다.

두 번째 태스크부터 이전 단계의 계수에 새 Expert 자리만큼 0을 채웁니다. 이전 기록과 현재 기록을 섞고 MSE와 AdamW(학습률 0.001)로 라우터만 10에폭 학습합니다. `--dmpel-replay-epochs`로 조절할 수 있습니다. 평균 손실이 가장 낮은 에폭의 라우터가 최종 체크포인트에 포함됩니다. 이후 학습을 위해 각 단계의 NPZ 파일도 보관합니다.

## 태스크별 정규화 평가

```bash
python3 scripts/eval_libero_per_task.py \
  --ssh-host yina_server --remote-root /home/yina/seokhwan/openpi \
  --gpu 6 --port 18025 --policy-config pi05_libero_dmpel_multimodal \
  --checkpoint checkpoints/pi05_libero_dmpel_multimodal/dmpel_mm_attn_ffn_libero10_58701_b32_seed42/task_04/9999 \
  --suite libero_10 --task-ids 5 8 7 0 1 --trials-per-task 50 --seed 7 \
  --output data/dmpel_mm_attn_ffn_libero10_58701_b32_seed42_task04.json
```

### 추론 중 Expert 선택 확인

서버와 데스크톱 모두 라우터 기록을 지원하는 코드를 사용합니다. 이 구조로 학습한 체크포인트에서는 라우터 기록을 위해 재학습할 필요가 없습니다. 아래 명령은 모카포트 태스크를 두 번 평가합니다.

```bash
python3 scripts/eval_libero_per_task.py \
  --ssh-host yina_server --remote-root /home/yina/seokhwan/openpi \
  --gpu 6 --port 18025 --policy-config pi05_libero_dmpel_multimodal \
  --checkpoint checkpoints/pi05_libero_dmpel_multimodal/dmpel_mm_attn_ffn_libero10_58701_b32_seed42/task_04/9999 \
  --suite libero_10 --task-ids 8 --trials-per-task 2 --seed 7 \
  --output data/dmpel_mm_task04_moka_trace.json --router-trace --live-preview
```

`--router-trace`는 매 추론 요청에서 실제로 사용한 Top-3 선택 후 계수를 기록합니다. `--live-preview`를 함께 쓰면 기본 카메라와 손목 카메라 옆에 그래프가 표시됩니다. Q 또는 Esc로 창을 닫아도 평가와 기록은 계속됩니다. 화면이 없는 환경에서는 `--live-preview`를 생략합니다. 서버와 클라이언트를 따로 실행할 때는 서버에 `--policy.router-trace`, 클라이언트에 `--args.router-trace-dir data/router`를 지정합니다.

열 순서는 체크포인트 옆 `completed.json`의 `seen_suite_task_ids`에서 읽습니다. 위 예시에서 E0~E4는 각각 태스크 5, 8, 7, 0, 1을 학습할 때 추가한 LoRA입니다. 강조된 열은 평가 태스크 때 추가한 Expert를 가리킵니다. 라우터는 이전 Expert를 포함한 모든 후보 중에서 그룹별로 최대 3개를 선택합니다. 기본 설정에서는 환경 5스텝마다 한 번 갱신됩니다.

- 막대 아래 숫자는 모델이 사용한 원본 계수입니다. 막대 위 비율은 각 계수를 해당 그룹 계수의 합으로 나눈 백분율입니다. 계수 합이 0인 행은 모두 0으로 표시합니다. LoRA A와 B를 각각 혼합하므로 비율만으로 최종 행동 기여도를 계산할 수 없습니다.
- `data/dmpel_mm_task04_moka_trace_details/router/task_08/episode_000.csv`에는 첫 에피소드의 추론 스텝, 성공 여부, 그룹, Expert 번호, 학습 태스크 ID, 원본 계수와 백분율이 기록됩니다. 첫 요청은 대기 스텝을 제외한 0번입니다.
- 같은 폴더의 `summary.csv`는 성공과 실패를 나눠 각 그룹과 Expert의 평균 계수, 평균 비율, 계수가 양수인 요청 비율(`active_pct`)을 집계합니다. 에피소드별로 먼저 평균을 내므로 긴 에피소드와 짧은 에피소드의 가중치가 같습니다.
