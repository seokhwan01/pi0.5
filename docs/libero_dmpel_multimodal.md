# π₀.₅ 멀티모달 DMPEL

학습에 `--dmpel-multimodal`, 평가에 `--policy-config pi05_libero_dmpel_multimodal`을 사용합니다.
기존 지시문 기반 DMPEL은 `--dmpel`과 `pi05_libero_dmpel`을 사용합니다. 두 설정의 체크포인트와 리플레이 파일은 호환되지 않습니다.

## LIBERO-10 학습

ER과 같은 LIBERO-10 계획의 첫 다섯 태스크(5, 8, 7, 0, 1)를 학습하는 예시입니다. 태스크 순서와 정규화는 계획 파일에서 읽습니다.

```bash
CUDA_VISIBLE_DEVICES=6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
  uv run --no-sync python scripts/train_libero10_lora.py \
  --dmpel-multimodal \
  --plan data/libero10_paper_order_quantile_plan/plan.json \
  --exp-name dmpel_mm_libero10_58701_b16_seed42 \
  --stop-after-tasks 5 --steps-per-task 10000 \
  --batch-size 16 --fsdp-devices 1 --seed 42
```

전역 배치 16은 GPU 두 장에서 각각 8개입니다. 같은 실험을 재개할 때는 기존 명령에 `--resume`을 추가합니다.
태스크마다 현재 태스크의 시연으로 π₀.₅의 flow matching 손실을 최적화합니다. 사전학습 가중치, Time MLP와 이전 LoRA는 고정합니다. 새 태스크의 LoRA A는 이전 A와 직교하도록 초기화하고 B는 0으로 초기화합니다.

| 라우터 출력 순서 | 대상 | rank |
| --- | --- | --- |
| 0 | SigLIP 13~26번 블록 Q·V (0부터 시작) | 8 |
| 1 | Gemma 2B 전체 18층 Q·V | 16 |
| 2 | Action Expert 전체 18층 Q·V | 32 |
| 3 | 액션 입력·출력 투영층 각각의 LoRA | 16 |

라우터는 매 관측에서 지시문 토큰 임베딩 평균, 기본·손목 카메라의 동결된 SigLIP 특징, 정규화된 로봇 상태를 받습니다. 카메라별 패치 평균을 쓰고, 정책 경로에서는 12번 블록의 출력을 재사용합니다. 각 그룹이 독립적으로 최대 3개 Expert를 선택합니다. 정책 학습 중에만 계수에 0.15 드롭아웃을 적용합니다.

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
  --checkpoint checkpoints/pi05_libero_dmpel_multimodal/dmpel_mm_libero10_58701_b16_seed42/task_04/9999 \
  --suite libero_10 --task-ids 5 8 7 0 1 --trials-per-task 50 --seed 7 \
  --output data/dmpel_mm_libero10_58701_b16_seed42_task04.json
```
