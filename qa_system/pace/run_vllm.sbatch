#!/bin/bash
# Run any command against a vLLM server on one PACE ICE GPU.
#
#   cd ~/scratch/FinanceBench-QA-RAG/qa_system
#   sbatch pace/run_vllm.sbatch python llm.py --json "What is 2+2?"
#   MODEL=Qwen/Qwen3-32B sbatch --gres=gpu:h200:1 pace/run_vllm.sbatch python answer.py
#
# The command sees LLM_PROVIDER=vllm and LLM_MODEL=$MODEL, so llm.py talks to this job's server.
# Logs: logs/vllm-<jobid>.out (job) and logs/vllm-server-<jobid>.log (server).

#SBATCH --job-name=fbqa-vllm
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00              # any H100 or H200 (H100 gets a 20k context)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/vllm-%j.out

set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-32B}
PORT=${PORT:-8000}
# Qwen3-32B bf16 weights take ~61 GB. On an 80 GB H100 only ~7 GB is left for the KV cache,
# which cannot hold a 32k context, so use a shorter window and a higher memory share there.
# (answer.py prompts are ~8k tokens + up to 8k output, so 20k is enough.)
GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$GPU_MEM_MIB" -lt 100000 ]; then
    MAX_LEN=${MAX_LEN:-20480}; GPU_UTIL=${GPU_UTIL:-0.95}
else
    MAX_LEN=${MAX_LEN:-32768}; GPU_UTIL=${GPU_UTIL:-0.90}
fi

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/scratch/envs/fbqa/bin/activate
export HF_HOME=~/scratch/.cache/huggingface
export HF_HUB_OFFLINE=1            # weights were downloaded on the login node; compute nodes need no internet

echo "[$(date +%T)] node $(hostname), GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "[$(date +%T)] starting vLLM: $MODEL (max_len $MAX_LEN, gpu_util $GPU_UTIL)"
# Reasoning models (Qwen3: "qwen3", gpt-oss: "openai_gptoss") think first; with a reasoning parser the
# JSON schema is enforced only on the final answer, not on the thinking. Set REASONING_PARSER="" to disable.
REASONING_PARSER=${REASONING_PARSER-qwen3}
# disable_any_whitespace (xgrammar backend only, so the backend is named): JSON output may not contain free whitespace between fields; without it the
# model can loop on tabs/newlines inside the JSON until max_tokens (seen on 4 of 150 questions).
vllm serve "$MODEL" --port "$PORT" --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" \
    ${REASONING_PARSER:+--reasoning-parser "$REASONING_PARSER"} \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
    > "logs/vllm-server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do                       # wait up to 20 min for weights to load
    if curl -sf "http://localhost:${PORT}/v1/models" > /dev/null; then break; fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "vLLM server died; see logs/vllm-server-${SLURM_JOB_ID}.log"; tail -20 "logs/vllm-server-${SLURM_JOB_ID}.log"; exit 1
    fi
    sleep 10
done
curl -sf "http://localhost:${PORT}/v1/models" > /dev/null || { echo "vLLM not ready after 20 min"; exit 1; }
echo "[$(date +%T)] vLLM ready"

export LLM_PROVIDER=vllm LLM_MODEL="$MODEL" LLM_BASE_URL="http://localhost:${PORT}/v1"
if [ $# -eq 0 ]; then set -- python llm.py --json "What is 17*3?"; fi
echo "[$(date +%T)] running: $*"
"$@"
echo "[$(date +%T)] done"
