#!/usr/bin/env bash
# One-time setup of the judging worker's environment on the server. Safe to run again.
#   env/   a venv made with the python the rPPG demo server's venv is made with (the conda env's python - conda itself is
#          not run and not changed), with --system-site-packages: it borrows that python's numpy, scipy, Pillow and the
#          CUDA 13 / cuDNN 9 libraries PyTorch uses there. The one thing installed, into this venv only, is the GPU build
#          of onnxruntime - the same version the program has for the CPU. Nothing is downloaded when the worker runs.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
BASE=${STUDYRHYTHM_BASE:-$(readlink -f "$D/../rppg_demo_server/env/bin/python")}
[ -x "$D/env/bin/python" ] || "$BASE" -m venv --system-site-packages "$D/env"
"$D/env/bin/python" -m pip install --no-input --disable-pip-version-check "onnxruntime-gpu==1.32.0"
chmod +x "$D/run.sh"
"$D/env/bin/python" -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
