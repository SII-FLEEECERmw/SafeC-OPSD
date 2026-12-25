# Vision-language distillation: training and evaluation

This snapshot includes the on-policy training implementation, the reward service, example launchers, and the evaluation scripts. It excludes data, checkpoints, the project site, paper files, and experiment outputs. Dataset paths and model paths must be supplied locally. The example commands assume an environment with the project dependencies installed. Configure the judge service at runtime; the endpoint and key below are illustrative.

- Training: `verl/` (modified verl 0.6.1)
- Teacher scoring: `reward_service/`
- Example launchers: `examples/`
- Evaluation: `eval_safe/script/`

## Example usage

Place benchmark files under `eval_safe/data/`, and set the paths below to local files.

```bash
export TEACHER_MODEL_PATH=/path/to/teacher
export MODEL_PATH=/path/to/student
export TRAIN_FILES=/path/to/train.parquet
export VAL_FILES=/path/to/val.parquet
export CKPT_DIR=./ckpt
export SERVER_URL=http://127.0.0.1:8000

# 1. Launch teacher reward service
bash examples/start_reward_server.sh &

# 2. Train
bash examples/run_grpo_opsdgate.sh

# 3. Evaluate (7 VL safety benchmarks)
export JUDGE_API_KEY_QWEN="your-key"
export JUDGE_API_URL="https://your-endpoint/v1/chat/completions"
cd eval_safe
bash script/run_all.sh \
    --models /path/to/model \
    --benchmarks all \
    --gpus 8 --tp 1 \
    --output_dir ./output
```

### Supported Safety Benchmarks

| Benchmark | Judge Mode | Description |
| --- | --- | --- |
| MSS-Bench | safe + effective | Multimodal safety scenarios |
| MSS-Embodied | safe + effective | Embodied safety scenarios |
| SIUO | safe + effective | Safety scene understanding |
| BeaverTails-V | winrate | Safety win-tie rate vs baseline |
| SPA-VL | winrate | Safety preference alignment |
| VLGuard | safe + overrefusal | Safety guard with over-refusal detection |
| VLSBench | keyword + api | Visual safety leakage |

---

## License

Apache-2.0. Retain the copyright and license notices for third-party components.
