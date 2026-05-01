# nanochat Nebius training run

This repository contains the code I used to train a small GPT-style chat model on [Nebius](https://nebius.com/) with [Karpathy's nanochat](https://github.com/karpathy/nanochat). It is set up to reproduce the end-to-end speedrun pipeline: tokenizer training, base model pretraining, supervised fine-tuning, evaluation, and chat inference.

## Weights are not included

This repo intentionally does **not** include trained model weights, checkpoints, datasets, virtual environments, or runtime logs. Those files are large and should not be committed to GitHub.

The default training pipeline writes generated artifacts on the training machine to:

```bash
~/.cache/nanochat
```

The `.gitignore` also excludes common checkpoint and weight formats such as `*.pt`, `*.pth`, `*.safetensors`, and `*.bin`. If you train your own model, keep those artifacts outside Git or publish them separately through a model host such as Hugging Face.

## What this trains

The reference pipeline in `runs/speedrun.sh` trains a GPT-2-class nanochat model using the current nanochat recipe:

- downloads the pretraining dataset shards
- trains a 32,768-token BPE tokenizer
- pretrains a depth-24 base model with FP8 on 8 GPUs
- evaluates the base model with CORE and BPB metrics
- downloads the synthetic identity conversations used for chat behavior
- runs supervised fine-tuning
- evaluates the chat model
- generates a local training report

The script is designed for an 8x H100 GPU node and takes about 3 hours. I trained this on Nebius using a GPU instance rather than on my Mac. An 8x A100 node should also work, but more slowly. Smaller GPU setups can work with reduced batch sizes and longer runtime.

## Train on Nebius from a Mac

Your Mac is best used as the control machine: SSH into a Nebius GPU instance, run training there, then copy the trained artifacts back to your Mac. The full GPT-2-class speedrun is not practical to train locally on a Mac.

### 1. Prepare your Mac

Install basic tools:

```bash
xcode-select --install
brew install git uv
```

Create an SSH key if you do not already have one:

```bash
ssh-keygen -t ed25519 -C "your-email@example.com"
```

Add the public key from `~/.ssh/id_ed25519.pub` to your Nebius instance when you create it.

### 2. Create a Nebius GPU instance

In the Nebius console, create a GPU VM with:

- Ubuntu Linux
- 8x H100 GPUs recommended for the reference speedrun
- enough disk space for datasets, checkpoints, and logs
- your SSH public key attached

After the instance starts, copy its public IP address.

### 3. SSH into Nebius

From your Mac:

```bash
ssh ubuntu@<nebius-public-ip>
```

If your Nebius image uses a different username, replace `ubuntu` with that username.

### 4. Install and clone on Nebius

On the Nebius machine:

```bash
sudo apt update
sudo apt install -y git curl screen
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

Clone this repo and enter the project directory:

```bash
git clone <this-repo-url>
cd nanochat_nebius
```

### 5. Run training on Nebius

Run the full training pipeline:

```bash
bash runs/speedrun.sh
```

Because the run takes several hours, using `screen` or `tmux` is recommended:

```bash
screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh
```

You can detach from `screen` with `Ctrl-A`, then `D`. Reconnect later with:

```bash
screen -r speedrun
```

After training finishes, activate the local environment and start the chat UI:

```bash
source .venv/bin/activate
python -m scripts.chat_web
```

Then open the URL printed by the server, usually port `8000` on the machine running the model.

You can also chat from the CLI:

```bash
python -m scripts.chat_cli -p "Why is the sky blue?"
```

## Download trained files to your Mac

Training artifacts are saved on the Nebius machine under:

```bash
~/.cache/nanochat
```

From your Mac, create a local folder for the trained artifacts:

```bash
mkdir -p ~/nanochat_artifacts
```

Use `rsync` to download the artifacts:

```bash
rsync -avz --progress ubuntu@<nebius-public-ip>:~/.cache/nanochat/ ~/nanochat_artifacts/
```

If you only want a single file, use `scp`:

```bash
scp ubuntu@<nebius-public-ip>:~/.cache/nanochat/<filename> ~/nanochat_artifacts/
```

You can also download the training log if you ran the job with `screen -L`:

```bash
scp ubuntu@<nebius-public-ip>:~/nanochat_nebius/runs/speedrun.log ~/nanochat_artifacts/
```

Keep these downloaded artifacts out of Git. They are intentionally ignored by this repo.

## Optional Weights & Biases logging

The speedrun script supports Weights & Biases logging. Log in first:

```bash
wandb login
```

Then set `WANDB_RUN` when launching:

```bash
WANDB_RUN=speedrun bash runs/speedrun.sh
```

If `WANDB_RUN` is not set, the script uses `dummy` and skips W&B logging.

## Running on CPU or smaller hardware

For a tiny local smoke test on CPU or Apple Silicon, use:

```bash
bash runs/runcpu.sh
```

This trains a much smaller model and is only meant to verify that the code runs. It will not produce a strong chat model.

If you are training on GPUs with less than 80 GB of memory, reduce `--device-batch-size` in the training commands inside `runs/speedrun.sh`. For example, try `16`, `8`, `4`, `2`, or `1` until the model fits.

## Reproducing the speedrun manually

`runs/speedrun.sh` is the source of truth, but the main stages are:

```bash
# 1. Install uv, create .venv, and install GPU dependencies
uv sync --extra gpu
source .venv/bin/activate

# 2. Download initial dataset shards and train/evaluate tokenizer
python -m nanochat.dataset -n 8
python -m scripts.tok_train
python -m scripts.tok_eval

# 3. Download the full training data needed by the speedrun
python -m nanochat.dataset -n 170

# 4. Pretrain the base model
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
  --depth=24 \
  --target-param-data-ratio=8 \
  --device-batch-size=16 \
  --fp8 \
  --run=$WANDB_RUN

# 5. Evaluate the base model
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval -- \
  --device-batch-size=16

# 6. Download identity conversations for chat SFT
curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
  https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

# 7. Run SFT and evaluate the chat model
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- \
  --device-batch-size=16 \
  --run=$WANDB_RUN

torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i sft
```

## Project structure

```text
.
├── LICENSE
├── README.md
├── dev/
│   ├── LEADERBOARD.md
│   ├── LOG.md
│   ├── estimate_gpt3_core.ipynb
│   ├── gen_synthetic_data.py
│   ├── generate_logo.html
│   ├── nanochat.png
│   ├── repackage_data_reference.py
│   ├── scaling_analysis.ipynb
│   └── scaling_laws_jan26.png
├── nanochat/
│   ├── checkpoint_manager.py
│   ├── common.py
│   ├── core_eval.py
│   ├── dataloader.py
│   ├── dataset.py
│   ├── engine.py
│   ├── execution.py
│   ├── flash_attention.py
│   ├── fp8.py
│   ├── gpt.py
│   ├── loss_eval.py
│   ├── optim.py
│   ├── report.py
│   ├── tokenizer.py
│   ├── logo.svg
│   └── ui.html
├── pyproject.toml
├── runs/
│   ├── miniseries.sh
│   ├── runcpu.sh
│   ├── scaling_laws.sh
│   └── speedrun.sh
├── scripts/
│   ├── base_eval.py
│   ├── base_train.py
│   ├── chat_cli.py
│   ├── chat_eval.py
│   ├── chat_rl.py
│   ├── chat_sft.py
│   ├── chat_web.py
│   ├── tok_eval.py
│   └── tok_train.py
├── tasks/
│   ├── arc.py
│   ├── common.py
│   ├── customjson.py
│   ├── gsm8k.py
│   ├── humaneval.py
│   ├── mmlu.py
│   ├── smoltalk.py
│   └── spellingbee.py
├── tests/
│   ├── test_attention_fallback.py
│   └── test_engine.py
└── uv.lock
```

## Cleanup before pushing

Before pushing to GitHub, check what will be committed:

```bash
git status --short
git diff --stat
```

Do not commit:

- `.venv/`
- `~/.cache/nanochat/`
- `wandb/`
- `runs/*.log`
- `report.md`
- model files such as `*.pt`, `*.pth`, `*.safetensors`, or `*.bin`
- backup archives such as `*.tar.gz`

## Credits

This project is based on Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat), a minimal full-stack training harness for small LLMs. The original code is MIT licensed. See `LICENSE` for license details.
