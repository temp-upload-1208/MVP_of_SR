#!/usr/bin/env bash
# Run the judging worker for one StudyRhythm program: the program starts this over SSH and talks to it through that
# connection (worker.py). No port, no service; nothing is fetched or sent anywhere while it runs.
#   run.sh                  the judging worker (worker.py)
#   run.sh llm [gpu0|gpu1]  the language model that looks at pictures (vlm.py, 2026-12-07), on that GPU (gpu0 if none)
# A key whose command is fixed to this file (the phone's) asks for the second in the command it sends: only these exact
# words are taken from there (SSH_ORIGINAL_COMMAND), anything else starts the judging worker as before.
D=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D/logs"
export PYTHONUNBUFFERED=1 DO_NOT_TRACK=1
if [ $# -eq 0 ] && [ -n "$SSH_ORIGINAL_COMMAND" ]; then
  case "$SSH_ORIGINAL_COMMAND" in
    "$D/run.sh llm gpu1") set -- llm gpu1 ;;
    "$D/run.sh llm gpu0"|"$D/run.sh llm") set -- llm gpu0 ;;
  esac
fi
# CUDA and cuDNN as the environment's own packages have them (the ones PyTorch uses there): on the library path
LIBS=$("$D/env/bin/python" -c 'import glob, os, sys; print(":".join(d for p in sys.path if p.endswith("site-packages") for d in sorted(glob.glob(os.path.join(p, "nvidia", "*", "lib")))))' < /dev/null 2>/dev/null)
export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$D"
if [ "$1" = "llm" ]; then
  case "$2" in gpu1) GPU=gpu1 ;; *) GPU=gpu0 ;; esac
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
  exec "$D/env/bin/python" -u "$D/vlm.py" "$GPU" 2>> "$D/logs/vlm.log"
fi
exec "$D/env/bin/python" -u "$D/worker.py" "$@" 2>> "$D/logs/worker.log"
