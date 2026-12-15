# openpi

openpi holds open-source models and packages for robotics, published by the [Physical Intelligence team](https://www.physicalintelligence.company/).

Currently, this repo contains three types of models:
- the [π₀ model](https://www.physicalintelligence.company/blog/pi0), a flow-based vision-language-action model (VLA).
- the [π₀-FAST model](https://www.physicalintelligence.company/research/fast), an autoregressive VLA, based on the FAST action tokenizer.
- the [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05), an upgraded version of π₀ with better open-world generalization trained with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation). Note that, in this repository, we currently only support the flow matching head for both $\pi_{0.5}$ training and inference.

For all models, we provide _base model_ checkpoints, pre-trained on 10k+ hours of robot data, and examples for using them out of the box or fine-tuning them to your own datasets.

This is an experiment: $\pi_0$ was developed for our own robots, which differ from the widely used platforms such as [ALOHA](https://tonyzhaozh.github.io/aloha/) and [DROID](https://droid-dataset.github.io/), and though we are optimistic that researchers and practitioners will be able to run creative new experiments adapting $\pi_0$ to their own platforms, we do not expect every such attempt to be successful. All this is to say: $\pi_0$ may or may not work for you, but you are welcome to try it and see!

## Updates

- [Sept 2025] We released PyTorch support in openpi.
- [Sept 2025] We released pi05, an upgraded version of pi0 with better open-world generalization.
- [Sept 2025]: We have added an [improved idle filter](examples/droid/README_train.md#data-filtering) for DROID training.
- [Jun 2025]: We have added [instructions](examples/droid/README_train.md) for using `openpi` to train VLAs on the full [DROID dataset](https://droid-dataset.github.io/). This is an approximate open-source implementation of the training pipeline used to train pi0-FAST-DROID. 


## Requirements

To run the models in this repository, you will need an NVIDIA GPU with at least the following specifications. These estimations assume a single GPU, but you can also use multiple GPUs with model parallelism to reduce per-GPU memory requirements by configuring `fsdp_devices` in the training config. Please also note that the current training script does not yet support multi-node training.

| Mode               | Memory Required | Example GPU        |
| ------------------ | --------------- | ------------------ |
| Inference          | > 8 GB          | RTX 4090           |
| Fine-Tuning (LoRA) | > 22.5 GB       | RTX 4090           |
| Fine-Tuning (Full) | > 70 GB         | A100 (80GB) / H100 |

The repo has been tested with Ubuntu 22.04, we do not currently support other operating systems.

## Installation

When cloning this repo, make sure to update submodules:

```bash
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git

# Or if you already cloned the repo:
git submodule update --init --recursive
```

We use [uv](https://docs.astral.sh/uv/) to manage Python dependencies. See the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/) to set it up. Once uv is installed, run the following to set up the environment:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

NOTE: `GIT_LFS_SKIP_SMUDGE=1` is needed to pull LeRobot as a dependency.

**Docker**: As an alternative to uv installation, we provide instructions for installing openpi using Docker. If you encounter issues with your system setup, consider using Docker to simplify installation. See [Docker Setup](docs/docker.md) for more details.




## Model Checkpoints

### Base Models
We provide multiple base VLA model checkpoints. These checkpoints have been pre-trained on 10k+ hours of robot data, and can be used for fine-tuning.

| Model        | Use Case    | Description                                                                                                 | Checkpoint Path                                |
| ------------ | ----------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| $\pi_0$      | Fine-Tuning | Base [π₀ model](https://www.physicalintelligence.company/blog/pi0) for fine-tuning                | `gs://openpi-assets/checkpoints/pi0_base`      |
| $\pi_0$-FAST | Fine-Tuning | Base autoregressive [π₀-FAST model](https://www.physicalintelligence.company/research/fast) for fine-tuning | `gs://openpi-assets/checkpoints/pi0_fast_base` |
| $\pi_{0.5}$    | Fine-Tuning | Base [π₀.₅ model](https://www.physicalintelligence.company/blog/pi05) for fine-tuning    | `gs://openpi-assets/checkpoints/pi05_base`      |

### Fine-Tuned Models
We also provide "expert" checkpoints for various robot platforms and tasks. These models are fine-tuned from the base models above and intended to run directly on the target robot. These may or may not work on your particular robot. Since these checkpoints were fine-tuned on relatively small datasets collected with more widely available robots, such as ALOHA and the DROID Franka setup, they might not generalize to your particular setup, though we found some of these, especially the DROID checkpoint, to generalize quite broadly in practice.

| Model                    | Use Case    | Description                                                                                                                                                                                              | Checkpoint Path                                       |
| ------------------------ | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| $\pi_0$-FAST-DROID       | Inference   | $\pi_0$-FAST model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): can perform a wide range of simple table-top manipulation tasks 0-shot in new scenes on the DROID robot platform | `gs://openpi-assets/checkpoints/pi0_fast_droid`       |
| $\pi_0$-DROID            | Fine-Tuning | $\pi_0$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/): faster inference than $\pi_0$-FAST-DROID, but may not follow language commands as well                                | `gs://openpi-assets/checkpoints/pi0_droid`            |
| $\pi_0$-ALOHA-towel      | Inference   | $\pi_0$ model fine-tuned on internal [ALOHA](https://tonyzhaozh.github.io/aloha/) data: can fold diverse towels 0-shot on ALOHA robot platforms                                                          | `gs://openpi-assets/checkpoints/pi0_aloha_towel`      |
| $\pi_0$-ALOHA-tupperware | Inference   | $\pi_0$ model fine-tuned on internal [ALOHA](https://tonyzhaozh.github.io/aloha/) data: can unpack food from a tupperware container                                                                                                             | `gs://openpi-assets/checkpoints/pi0_aloha_tupperware` |
| $\pi_0$-ALOHA-pen-uncap  | Inference   | $\pi_0$ model fine-tuned on public [ALOHA](https://dit-policy.github.io/) data: can uncap a pen                                                                                                          | `gs://openpi-assets/checkpoints/pi0_aloha_pen_uncap`  |
| $\pi_{0.5}$-LIBERO      | Inference   | $\pi_{0.5}$ model fine-tuned for the [LIBERO](https://libero-project.github.io/datasets) benchmark: gets state-of-the-art performance (see [LIBERO README](examples/libero/README.md)) | `gs://openpi-assets/checkpoints/pi05_libero`      |
| $\pi_{0.5}$-DROID      | Inference / Fine-Tuning | $\pi_{0.5}$ model fine-tuned on the [DROID dataset](https://droid-dataset.github.io/) with [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation): fast inference and good language-following | `gs://openpi-assets/checkpoints/pi05_droid`      |


By default, checkpoints are automatically downloaded from `gs://openpi-assets` and are cached in `~/.cache/openpi` when needed. You can overwrite the download path by setting the `OPENPI_DATA_HOME` environment variable.




## Running Inference for a Pre-Trained Model

Our pre-trained model checkpoints can be run with a few lines of code (here our $\pi_0$-FAST-DROID model):
```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")

# Create a trained policy.
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference on a dummy example.
example = {
    "observation/exterior_image_1_left": ...,
    "observation/wrist_image_left": ...,
    ...
    "prompt": "pick up the fork"
}
action_chunk = policy.infer(example)["actions"]
```
You can also test this out in the [example notebook](examples/inference.ipynb).

We provide detailed step-by-step examples for running inference of our pre-trained checkpoints on [DROID](examples/droid/README.md) and [ALOHA](examples/aloha_real/README.md) robots.

**Remote Inference**: We provide [examples and code](docs/remote_inference.md) for running inference of our models **remotely**: the model can run on a different server and stream actions to the robot via a websocket connection. This makes it easy to use more powerful GPUs off-robot and keep robot and policy environments separate.

**Test inference without a robot**: We provide a [script](examples/simple_client/README.md) for testing inference without a robot. This script will generate a random observation and run inference with the model. See [here](examples/simple_client/README.md) for more details.





## Fine-Tuning Base Models on Your Own Data

We will fine-tune the $\pi_{0.5}$ model on the [LIBERO dataset](https://libero-project.github.io/datasets) as a running example for how to fine-tune a base model on your own data. We will explain three steps:
1. Convert your data to a LeRobot dataset (which we use for training)
2. Defining training configs and running training
3. Spinning up a policy server and running inference

### 1. Convert your data to a LeRobot dataset

We provide a minimal example script for converting LIBERO data to a LeRobot dataset in [`examples/libero/convert_libero_data_to_lerobot.py`](examples/libero/convert_libero_data_to_lerobot.py). You can easily modify it to convert your own data! You can download the raw LIBERO dataset from [here](https://huggingface.co/datasets/openvla/modified_libero_rlds), and run the script with:

```bash
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/libero/data
```

**Note:** If you just want to fine-tune on LIBERO, you can skip this step, because our LIBERO fine-tuning configs point to a pre-converted LIBERO dataset. This step is merely an example that you can adapt to your own data.

### 2. Defining training configs and running training

To fine-tune a base model on your own data, you need to define configs for data processing and training. We provide example configs with detailed comments for LIBERO below, which you can modify for your own dataset:

- [`LiberoInputs` and `LiberoOutputs`](src/openpi/policies/libero_policy.py): Defines the data mapping from the LIBERO environment to the model and vice versa. Will be used for both, training and inference.
- [`LeRobotLiberoDataConfig`](src/openpi/training/config.py): Defines how to process raw LIBERO data from LeRobot dataset for training.
- [`TrainConfig`](src/openpi/training/config.py): Defines fine-tuning hyperparameters, data config, and weight loader.

We provide example fine-tuning configs for [π₀](src/openpi/training/config.py), [π₀-FAST](src/openpi/training/config.py), and [π₀.₅](src/openpi/training/config.py) on LIBERO data.

Before we can run training, we need to compute the normalization statistics for the training data. Run the script below with the name of your training config:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

Now we can kick off training with the following command (the `--overwrite` flag is used to overwrite existing checkpoints if you rerun fine-tuning with the same config):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

The command will log training progress to the console and save checkpoints to the `checkpoints` directory. You can also monitor training progress on the Weights & Biases dashboard. For maximally using the GPU memory, set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` before running training -- this enables JAX to use up to 90% of the GPU memory (vs. the default of 75%).

**Note:** We provide functionality for *reloading* normalization statistics for state / action normalization from pre-training. This can be beneficial if you are fine-tuning to a new task on a robot that was part of our pre-training mixture. For more details on how to reload normalization statistics, see the [norm_stats.md](docs/norm_stats.md) file.

### 3. Spinning up a policy server and running inference

Once training is complete, we can run inference by spinning up a policy server and then querying it from a LIBERO evaluation script. Launching a model server is easy (we use the checkpoint for iteration 20,000 for this example, modify as needed):

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

This will spin up a server that listens on port 8000 and waits for observations to be sent to it. We can then run an evaluation script (or robot runtime) that queries the server.

For running the LIBERO eval in particular, we provide (and recommend using) a Dockerized workflow that handles both the policy server and the evaluation script together. See the [LIBERO README](examples/libero/README.md) for more details.

If you want to embed a policy server call in your own robot runtime, we have a minimal example of how to do so in the [remote inference docs](docs/remote_inference.md).



### More Examples

We provide more examples for how to fine-tune and run inference with our models on the ALOHA platform in the following READMEs:
- [ALOHA Simulator](examples/aloha_sim)
- [ALOHA Real](examples/aloha_real)
- [UR5](examples/ur5)

## PyTorch Support

openpi now provides PyTorch implementations of π₀ and π₀.₅ models alongside the original JAX versions! The PyTorch implementation has been validated on the LIBERO benchmark (both inference and finetuning). A few features are currently not supported (this may change in the future):

- The π₀-FAST model
- Mixed precision training
- FSDP (fully-sharded data parallelism) training
- LoRA (low-rank adaptation) training
- EMA (exponential moving average) weights during training

### Setup
1. Make sure that you have the latest version of all dependencies installed: `uv sync`

2. Double check that you have transformers 4.53.2 installed: `uv pip show transformers`

3. Apply the transformers library patches:
   ```bash
   cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
   ```

This overwrites several files in the transformers library with necessary model changes: 1) supporting AdaRMS, 2) correctly controlling the precision of activations, and 3) allowing the KV cache to be used without being updated.

**WARNING**: With the default uv link mode (hardlink), this will permanently affect the transformers library in your uv cache, meaning the changes will survive reinstallations of transformers and could even propagate to other projects that use transformers. To fully undo this operation, you must run `uv cache clean transformers`.

### Converting JAX Models to PyTorch

To convert a JAX model checkpoint to PyTorch format:

```bash
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config name> \
    --output_path /path/to/converted/pytorch/checkpoint
```

### Running Inference with PyTorch

The PyTorch implementation uses the same API as the JAX version - you only need to change the checkpoint path to point to the converted PyTorch model:

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = "/path/to/converted/pytorch/checkpoint"

# Create a trained policy (automatically detects PyTorch format)
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# Run inference (same API as JAX)
action_chunk = policy.infer(example)["actions"]
```

### Policy Server with PyTorch

The policy server works identically with PyTorch models - just point to the converted checkpoint directory:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_droid \
    --policy.dir=/path/to/converted/pytorch/checkpoint
```

### Finetuning with PyTorch

To finetune a model in PyTorch:

1. Convert the JAX base model to PyTorch format:
   ```bash
   uv run examples/convert_jax_model_to_pytorch.py \
       --config_name <config name> \
       --checkpoint_dir /path/to/jax/base/model \
       --output_path /path/to/pytorch/base/model
   ```

2. Specify the converted PyTorch model path in your config using `pytorch_weight_path`

3. Launch training using one of these modes:

```bash
# Single GPU training:
uv run scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>

# Example:
uv run scripts/train_pytorch.py debug --exp_name pytorch_test
uv run scripts/train_pytorch.py debug --exp_name pytorch_test --resume  # Resume from latest checkpoint

# Multi-GPU training (single node):
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>

# Example:
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume

# Multi-Node Training:
uv run torchrun \
    --nnodes=<num_nodes> \
    --nproc_per_node=<gpus_per_node> \
    --node_rank=<rank_of_node> \
    --master_addr=<master_ip> \
    --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>
```

### Precision Settings

JAX and PyTorch implementations handle precision as follows:

**JAX:**
1. Inference: most weights and computations in bfloat16, with a few computations in float32 for stability
2. Training: defaults to mixed precision: weights and gradients in float32, (most) activations and computations in bfloat16. You can change to full float32 training by setting `dtype` to float32 in the config.

**PyTorch:**
1. Inference: matches JAX -- most weights and computations in bfloat16, with a few weights converted to float32 for stability
2. Training: supports either full bfloat16 (default) or full float32. You can change it by setting `pytorch_training_precision` in the config. bfloat16 uses less memory but exhibits higher losses compared to float32. Mixed precision is not yet supported.

With torch.compile, inference speed is comparable between JAX and PyTorch.

## Pi0.5로 LIBERO-10 지속 학습

아래 실험은 `pi05_base`에서 시작하고 같은 `data/libero10_plan/plan.json`을 사용합니다. 명령 예시는 기본 태스크 순서에서 **태스크 0~4를 각각 10,000스텝** 학습합니다. 전체 10개를 학습하려면 `--stop-after-tasks 10`을 지정합니다. 서버 저장소 루트에서 실행하고, GPU 번호는 배정받은 번호로 바꿉니다. 중단된 실험을 이어서 실행하려면 원래 명령에 `--resume`을 붙입니다.

| 방법 | 학습 설정 | 사용하는 시연 |
| --- | --- | --- |
| 일반 SeqLoRA | JAX. SigLIP 전체, Gemma와 Action Expert의 Attention·FFN LoRA | 현재 태스크 |
| KeepLoRA | PyTorch. 세 모듈의 Attention K/V에 KeepLoRA | 현재 태스크 |
| InfLoRA | PyTorch. 세 모듈의 Attention K/V에 InfLoRA | 현재 태스크 |
| SeqLoRA + ER | 일반 SeqLoRA와 같은 JAX 모델 설정 | 현재 태스크와 이전 태스크당 100개 또는 각 태스크 실제 샘플의 10% |

### 공통 준비

환경 설치와 LIBERO-10 계획 파일 생성은 준비 안내의 1절과 3절을 따릅니다. KeepLoRA와 InfLoRA는 준비 안내 2절대로 기본 모델을 PyTorch로 변환해야 합니다. `data/libero10_plan/plan.json`과 `checkpoints/pi05_base_pytorch/model.safetensors`가 이미 있으면 해당 파일을 재사용합니다. 두 JAX 실험은 `pi05_base`의 JAX 가중치를 기본으로 불러옵니다. [환경·데이터 준비 안내](docs/libero10_training.md)

새 KeepLoRA와 InfLoRA 실행의 기본 LoRA rank는 SigLIP 10, Gemma 16, Action Expert 32입니다. `--rank 10`으로 세 모듈을 공통 rank 10으로 설정하거나 `--siglip-rank`, `--gemma-rank`, `--action-expert-rank`로 개별 값을 지정할 수 있습니다. 새 rank로 학습할 때는 새 출력 폴더를 사용합니다. `--resume`은 저장된 rank를 복원합니다.

### 1. 일반 SeqLoRA

```bash
CUDA_VISIBLE_DEVICES=6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
  uv run --no-sync scripts/train_libero10_lora.py \
  --plan data/libero10_plan/plan.json --exp-name seq_lora_5tasks \
  --stop-after-tasks 5 --steps-per-task 10000 --batch-size 2 --fsdp-devices 1
```

### 2. KeepLoRA

SigLIP 27개, Gemma 18개, Action Expert 18개 블록의 Attention K/V에 적용합니다. 각 태스크 시작 시 행동 예측 손실의 gradient에서 사전학습 가중치와 이전 태스크 activation의 주요 방향을 제거합니다. 투영한 gradient로 LoRA를 초기화하고 입력 쪽 `lora_A`를 고정한 채 `lora_B`를 학습합니다. bfloat16을 지원하는 CUDA GPU 한 장을 사용합니다. [KeepLoRA 논문](https://arxiv.org/abs/2601.19659)

새 실행은 원본 MTIL처럼 전치한 activation 배치를 위치별로 누적합니다. 태스크가 끝나면 기존 보호 방향을 제거한 feature 행렬에 직접 SVD를 적용하고 특이값의 제곱으로 새 보호 방향을 고릅니다. `run.json`의 `protection_update`가 `mtil`로 기록됩니다. 기존 공분산 방식으로 시작한 실험은 `--resume`으로 같은 방식을 이어갑니다. MTIL 방식으로 시작하려면 새 출력 폴더를 지정합니다.

```bash
CUDA_VISIBLE_DEVICES=7 uv run --no-sync scripts/train_libero10_keeplora.py \
  --batch-size 1 \
  --plan data/libero10_plan/plan.json \
  --base-weights checkpoints/pi05_base_pytorch \
  --output checkpoints/libero10_keeplora_mtil_5tasks \
  --stop-after-tasks 5 --steps-per-task 10000 --stat-batches 128
```

새 KeepLoRA 실행의 기본 학습률은 태스크당 warmup 100스텝, 최대 `5e-4`, 태스크 종료를 기준으로 코사인 감쇠입니다. `--resume`은 실행에 저장된 학습률 스케줄을 사용합니다. W&B의 `loss`, `grad_norm`, `param_norm`은 기본 Pi0.5 학습과 같은 100스텝 구간으로 평균을 내고, `camera_views`에 태스크별 첫 배치의 입력 이미지를 기록합니다.

`--stat-batches`는 태스크 시작 시 gradient를 구할 배치 수와 태스크 종료 후 activation을 수집할 배치 수입니다. 정규화에는 계획 파일 옆의 `norm_stats.json`을 사용합니다. 실행만 점검하려면 별도 출력 폴더에서 처음 두 태스크를 각각 2스텝씩 돌립니다.

```bash
CUDA_VISIBLE_DEVICES=7 uv run --no-sync scripts/train_libero10_keeplora.py \
  --batch-size 1 \
  --plan data/libero10_plan/plan.json \
  --base-weights checkpoints/pi05_base_pytorch \
  --output checkpoints/libero10_keeplora_smoke \
  --stop-after-tasks 2 --steps-per-task 2 --stat-batches 2
```

기존 KeepLoRA 실행에서 초기 gradient 에너지를 확인하려면 아래처럼 태스크 위치를 지정합니다. 실행 당시의 설정과 시작 체크포인트로 통계 배치만 계산합니다. 출력의 `allowed_pct_of_raw`는 보호 공간을 제외하고 남은 비율이고, `lora_pct_of_raw`는 LoRA가 선택한 방향에 담긴 비율입니다.

```bash
CUDA_VISIBLE_DEVICES=7 uv run --no-sync scripts/train_libero10_keeplora.py \
  --output checkpoints/libero10_keeplora_5tasks --measure-gradients 0 \
  --gradient-report data/keeplora_gradient_task_00.json
```

### 3. InfLoRA

SigLIP·Gemma·Action Expert의 Attention K/V에 적용합니다. 각 태스크 시작 시 입력 activation과 이전 태스크의 DualGPM 보호 공간으로 `lora_A`를 초기화해 고정하고, `lora_B`를 학습합니다. 기본 배치는 1, 통계는 128배치, 최대 LR은 `5e-4`, warmup은 100스텝입니다. W&B는 KeepLoRA와 같은 주기로 학습 지표와 카메라 이미지를 기록합니다.

```bash
CUDA_VISIBLE_DEVICES=7 uv run --no-sync scripts/train_libero10_inflora.py \
  --plan data/libero10_plan/plan.json \
  --base-weights checkpoints/pi05_base_pytorch \
  --output checkpoints/libero10_inflora_all_5tasks \
  --stop-after-tasks 5 --steps-per-task 10000
```

새 실행에서 SigLIP K/V에만 적용하려면 `--inflora-targets vision`을 추가합니다. 기존 InfLoRA 실험을 이어서 학습하려면 `train_libero10_inflora.py`에 같은 출력 경로와 `--resume`을 지정합니다. 저장된 적용 범위가 복원됩니다.

기존 InfLoRA 실행에서도 KeepLoRA와 같은 기준으로 초기 gradient 에너지를 측정할 수 있습니다. 직전 모델과 DualGPM을 읽고, 해당 태스크의 `training.pt`에 저장된 고정 `lora_A`가 gradient를 얼마나 담는지 계산합니다. 아래 예시는 태스크 4를 시작할 때를 측정합니다.

```bash
CUDA_VISIBLE_DEVICES=6 uv run --no-sync scripts/train_libero10_inflora.py \
  --output checkpoints/libero10_inflora_all_5tasks --measure-gradients 4 \
  --gradient-report data/inflora_r10_gradient/task_04.json
```

### 4. SeqLoRA + ER

논문의 2% 설정에 맞춰 태스크마다 시작 프레임 100개를 중복 없이 뽑아 실험 폴더의 `replay_indices.npy`에 저장합니다. 첫 태스크는 현재 데이터로만 학습합니다. 이후에는 현재 태스크와 이전 모든 태스크의 버퍼를 1:1로 섞습니다. 예를 들어 태스크 4를 학습할 때 리플레이 후보는 태스크 0~3에서 고른 400개입니다. [ER 논문](https://arxiv.org/html/2603.03818v2#A2.SS1)

```bash
CUDA_VISIBLE_DEVICES=6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
  uv run --no-sync scripts/train_libero10_lora.py \
  --plan data/libero10_plan/plan.json --exp-name seq_lora_er2_5tasks \
  --replay-2pct --stop-after-tasks 5 --steps-per-task 10000 --batch-size 2 --fsdp-devices 1
```

새 ER 실험에서 `--batch-size`는 **현재 태스크에서 가져오는 샘플 수**입니다. 두 번째 태스크부터 이전 태스크 전체를 합친 버퍼에서 같은 수를 추가합니다. 위 명령은 첫 태스크에서 2개, 이후에는 현재 2개와 리플레이 2개를 합쳐 4개로 학습합니다. `--batch-size 8`이면 첫 태스크는 8개, 이후는 8 + 8 = 16개입니다. 각 단계의 전체 배치는 GPU 수로 나누어떨어져야 합니다.

새 ER 실험의 `run.json`에는 `"er_batch_mode": "per_loader"`가 기록됩니다. 이 항목이 없는 기존 실험은 원래 명령에 `--resume`을 추가하면 기존 전체 배치 기준과 저장된 인덱스를 유지합니다. 예를 들어 기존 배치 16은 첫 태스크 16개, 이후 8 + 8개입니다.

`--replay-10pct`는 각 태스크의 실제 샘플 수에서 10%를 계산해 소수점 아래를 버립니다. 예를 들어 샘플이 9,571개면 957개를 보관합니다. 위 명령의 `--replay-2pct`를 `--replay-10pct`로 바꾸고 `--exp-name seq_lora_er10_actual_5tasks`처럼 새 실험 이름을 사용하세요. 배치는 계속 1:1로 섞습니다. 이전에 500개 고정으로 시작한 실험은 `--resume`에서 저장된 500개 설정을 이어갑니다.

태스크마다 1,000개로 고정하려면 `--replay-samples-per-task 1000 --exp-name seq_lora_er1000_5tasks`를 사용합니다. 태스크 04를 학습할 때는 이전 네 태스크의 샘플 총 4,000개가 리플레이 후보입니다.

#### π0.5의 태스크별 분위수 정규화로 새 ER 실험 실행

`--per-task-norm`으로 계획을 만들면 상태와 행동의 1%·99% 분위수(`q01`, `q99`)를 태스크별로 저장합니다. 학습 배치 안에서 현재 샘플과 리플레이 샘플 각각에 그 샘플의 원래 태스크 통계를 적용합니다. 논문의 π0 정규화와 별도로 비교하려면 `--per-task-zscore`로 평균·표준편차를 사용하는 계획을 만들 수 있습니다.

```bash
uv run --no-sync python scripts/prepare_libero10.py \
  --data-root data/openpi_libero --output data/libero10_paper_order_quantile_plan \
  --task-order 5 8 7 0 1 3 4 6 9 2 --per-task-norm

CUDA_VISIBLE_DEVICES=6,7 uv run --no-sync scripts/train_libero10_lora.py \
  --plan data/libero10_paper_order_quantile_plan/plan.json --exp-name seq_lora_er1000_paper_quantile_seed42_per_loader8 \
  --replay-samples-per-task 1000 --stop-after-tasks 5 --steps-per-task 10000 --batch-size 8 --fsdp-devices 1
```

이 모드의 체크포인트는 지금까지 학습한 각 태스크 통계를 포함합니다. 평가 방식은 서버를 시작할 때 선택합니다.

- **체크포인트 단계 통계로 평가:** 서버에 `--policy.stage-norm-task-id <마지막으로 학습한 LIBERO ID>`를 지정합니다. 논문 순서의 `task_04/9999`는 마지막 학습 태스크가 ID `1`이므로 서버를 `--policy.stage-norm-task-id 1`로 한 번 띄우고, 클라이언트에서 `--args.task-ids 5 8 7 0 1`을 평가합니다. 추론 요청에는 평가 태스크 ID를 넣지 않으며, 전체 평가에 ID `1` 통계를 적용합니다. 결과 JSON에 선택한 `stage_norm_task_id`가 기록됩니다.
- **평가 태스크별 통계로 평가:** 서버에 `--policy.norm-task-id <평가할 LIBERO ID>`를 지정하고, 클라이언트의 `--args.task-ids`에도 그 ID 하나를 지정합니다. 예를 들어 `task_04/9999`로 책 넣기를 평가하려면 양쪽에 ID `5`를 지정합니다. 태스크마다 서버를 다시 띄우고 결과 JSON 경로를 따로 지정합니다.

평가 태스크별 통계로 자동 평가하려면 데스크톱에서 아래 명령을 한 번 실행합니다. `yina_server`는 SSH 별칭입니다. 스크립트는 체크포인트의 `completed.json`에서 학습 순서를 읽고, 태스크마다 GPU 서버를 해당 통계로 띄운 뒤 로컬 MuJoCo 평가를 실행합니다. 기본값은 태스크당 50회입니다. 이전 5회 평가와 맞추려면 `--trials-per-task 5`를 추가합니다.

```bash
python3 scripts/eval_libero_per_task.py \
  --ssh-host yina_server --remote-root /home/yina/seokhwan/openpi --gpu 6 \
  --checkpoint checkpoints/pi05_libero_seq_lora/seq_lora_er1000_paper_quantile_seed42_per_loader8/task_04/9999 \
  --output data/libero10_seq_lora_er1000_paper_quantile_seed42_per_loader8_eval_own_norm/task_04.json
```

합산 결과는 `--output`에, 태스크별 JSON과 로그는 옆의 `task_04_details/`에 저장합니다. 같은 명령으로 재실행하면 저장된 태스크는 건너뜁니다. 기본 포트 `18023`이 사용 중이면 `--port`를 바꾸고, 영상이 필요하면 `--save-videos`를 추가합니다.

네 실험 모두 W&B 기록이 기본으로 켜져 있습니다. 서버에서 W&B에 로그인하고 `WANDB_PROJECT`와 `WANDB_ENTITY`로 프로젝트와 계정을 지정할 수 있습니다. 태스크별 W&B 런 ID는 `wandb_id.txt`에 저장합니다. 업로드를 끄려면 학습 명령에 `--no-wandb-enabled`를 붙입니다. 두 JAX 실험은 각 단계의 `metrics.jsonl`에도 학습 지표를 기록합니다.

### 서버 추론과 로컬 평가

아래는 태스크 0과 1을 학습한 뒤의 체크포인트입니다. 서버를 띄울 때 실험에 맞는 정책 설정과 경로를 사용합니다. JAX에서 10,000스텝을 학습한 단계의 최종 체크포인트 번호는 `9999`입니다.

| 방법 | 정책 설정 | 두 번째 단계 체크포인트 |
| --- | --- | --- |
| 일반 SeqLoRA | `pi05_libero_seq_lora` | `checkpoints/pi05_libero_seq_lora/seq_lora_5tasks/task_01/9999` |
| KeepLoRA | `pi05_libero` | `checkpoints/libero10_keeplora_5tasks/task_01` |
| InfLoRA | `pi05_libero` | `checkpoints/libero10_inflora_all_5tasks/task_01` |
| SeqLoRA + 2% ER | `pi05_libero_seq_lora` | `checkpoints/pi05_libero_seq_lora/seq_lora_er2_5tasks/task_01/9999` |

KeepLoRA 서버 실행 예시입니다. 두 JAX 실험을 서빙할 때는 `JAX_PLATFORMS=cpu`를 빼고 표의 설정과 경로를 넣습니다.

```bash
CUDA_VISIBLE_DEVICES=7 JAX_PLATFORMS=cpu uv run --no-sync scripts/serve_policy.py \
  --port 8018 policy:checkpoint --policy.config pi05_libero \
  --policy.dir checkpoints/libero10_keeplora_5tasks/task_01
```

로컬에서는 LIBERO 환경을 활성화합니다. 아래 예시는 SSH 터널(`ssh -N -L 8018:127.0.0.1:8018 USER@SERVER`)을 열어둔 상태에서 태스크 0과 1을 각각 5번 평가하고 JSON과 MP4를 저장합니다. 다른 단계를 평가할 때는 해당 체크포인트의 `completed.json`에 기록된 `seen_suite_task_ids`로 바꾸고, 각 단계의 JSON과 영상 경로에 해당 단계 번호를 씁니다. [LIBERO 환경 설정](examples/libero/README.md#without-docker-not-recommended)

```bash
MUJOCO_GL=egl python examples/libero/main.py \
  --args.host 127.0.0.1 --args.port 8018 --args.task-suite-name libero_10 \
  --args.task-ids 0 1 --args.num-trials-per-task 5 \
  --args.results-path data/libero10_keeplora_eval/task_01.json \
  --args.video-out-path data/libero10_keeplora_eval/videos_task_01
```

방법별로 평가 결과 폴더를 따로 두고, 각 방법의 `task_00.json`부터 `task_04.json`까지 모아 CL 결과표를 생성합니다. 평가 머신이 따로 있다면 서버의 `data/libero10_plan/plan.json`을 같은 상대 경로에 복사합니다.

```bash
python3 scripts/summarize_libero10_cl.py \
  --plan data/libero10_plan/plan.json --results-dir data/libero10_keeplora_eval \
  --stages 5 --method 'Pi0.5 + KeepLoRA'
```

### LIBERO-Goal에서 학습 및 평가

같은 `data/openpi_libero` 학습 데이터와 `pi05_base_pytorch`를 사용합니다. 이미 내려받은 전체 LIBERO 데이터에는 Goal이 들어 있습니다. Goal의 태스크 번호와 첫 태스크의 정규화 통계는 아래처럼 별도 계획에 저장합니다. `--freeze-vision`은 SigLIP을 고정하고 Gemma와 Action Expert의 K/V에만 LoRA와 보호공간을 적용합니다. 두 방법 모두 이 옵션을 지원합니다.

첫 태스크의 그리퍼 분위수 범위가 0에 가까우면 LIBERO의 명령 범위 `[-1, 1]`을 사용합니다. 이미 만든 계획에서 두 그리퍼 분위수가 같다면 새 경로에 계획을 만들고 베이스 체크포인트부터 다시 학습합니다.

```bash
.venv/bin/python scripts/prepare_libero10.py \
  --suite libero_goal --data-root data/openpi_libero --output data/libero_goal_plan

METHOD=inflora  # KeepLoRA로 학습하려면 keeplora
CUDA_VISIBLE_DEVICES=7 .venv/bin/python "scripts/train_libero10_${METHOD}.py" \
  --plan data/libero_goal_plan/plan.json --base-weights checkpoints/pi05_base_pytorch \
  --output "checkpoints/libero_goal_${METHOD}_vfreeze_3tasks" \
  --freeze-vision --gemma-rank 16 --action-expert-rank 32 \
  --stop-after-tasks 3 --steps-per-task 10000 --batch-size 1 --stat-batches 128
```

기본 순서에서는 Goal의 태스크 0, 1, 2를 학습합니다. 최종 체크포인트 `checkpoints/libero_goal_${METHOD}_vfreeze_3tasks/task_02`를 `--policy.config pi05_libero`로 올리고, 평가 클라이언트에 `--args.task-suite-name libero_goal --args.task-ids 0 1 2`를 지정합니다. 단계별 CL 결과표를 만들려면 각 단계의 결과 JSON을 저장하고 집계기에 Goal 계획과 `--stages 3`을 전달합니다.

두 학습 스크립트에서 `--action-expert-threshold 0.99`를 추가하면 Action Expert의 이전 태스크 보호 임계값만 `0.99`로 고정합니다. `--gemma-threshold`, `--siglip-threshold`도 모듈별 고정값을 지정합니다. 옵션을 생략한 모듈에는 `--threshold-start`와 `--threshold-end`의 공통 스케줄을 적용합니다. KeepLoRA의 사전학습 보호는 `--weight-energy`로 따로 설정합니다.

## Troubleshooting

We will collect common issues and their solutions here. If you encounter an issue, please check here first. If you can't find a solution, please file an issue on the repo (see [here](CONTRIBUTING.md) for guidelines).

| Issue                                     | Resolution                                                                                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `uv sync` fails with dependency conflicts | Try removing the virtual environment directory (`rm -rf .venv`) and running `uv sync` again. If issues persist, check that you have the latest version of `uv` installed (`uv self update`). |
| Training runs out of GPU memory           | Make sure you set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` (or higher) before running training to allow JAX to use more GPU memory. You can also use `--fsdp-devices <n>` where `<n>` is your number of GPUs, to enable [fully-sharded data parallelism](https://engineering.fb.com/2021/07/15/open-source/fsdp/), which reduces memory usage in exchange for slower training (the amount of slowdown depends on your particular setup). If you are still running out of memory, you may want to consider disabling EMA.        |
| Policy server connection errors           | Check that the server is running and listening on the expected port. Verify network connectivity and firewall settings between client and server.                                            |
| Missing norm stats error when training    | Run `scripts/compute_norm_stats.py` with your config name before starting training.                                                                                                          |
| Dataset download fails                    | Check your internet connection. For HuggingFace datasets, ensure you're logged in (`huggingface-cli login`).                                                                                 |
| CUDA/GPU errors                           | Verify NVIDIA drivers are installed correctly. For Docker, ensure nvidia-container-toolkit is installed. Check GPU compatibility. You do NOT need CUDA libraries installed at a system level --- they will be installed via uv. You may even want to try *uninstalling* system CUDA libraries if you run into CUDA issues, since system libraries can sometimes cause conflicts. |
| Import errors when running examples       | Make sure you've installed all dependencies with `uv sync`. Some examples may have additional requirements listed in their READMEs.                    |
| Action dimensions mismatch                | Verify your data processing transforms match the expected input/output dimensions of your robot. Check the action space definitions in your policy classes.                                  |
| Diverging training loss                            | Check the `q01`, `q99`, and `std` values in `norm_stats.json` for your dataset. Certain dimensions that are rarely used can end up with very small `q01`, `q99`, or `std` values, leading to huge states and actions after normalization. You can manually adjust the norm stats as a workaround. |
