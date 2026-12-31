set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
py=@DATA_ROOT@/envs/easyr1/bin/python
trap 'echo $? >cpu.exit' EXIT
rm -f tiny.exit
sha256sum --quiet -c runtime.sha256
CAPTION_GRPO_CODE="$PWD/runtime/formal_v1/code_grpo" PYTHONPATH="$PWD/runtime/formal_v1/code_grpo:$PWD/runtime/formal_v1:@EASYR1_ROOT@" "$py" -B saver_check.py >saver.log 2> saver.stderr
"$py" -B remote_cpu.py >headers.json
"$py" -B cpu.py >PREFLIGHT.json
sha256sum parity_inputs/* >parity8.sha256
cat PREFLIGHT.json
CAPTION_GRPO_CODE="$PWD/runtime/formal_v1/code_grpo" PYTHONPATH="$PWD/runtime/formal_v1/code_grpo:$PWD/runtime/formal_v1:@EASYR1_ROOT@" "$py" -B tiny_check.py >tiny.log 2>&1
echo 0 >tiny.exit
tail -1 tiny.log
