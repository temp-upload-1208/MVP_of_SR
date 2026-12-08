#!/usr/bin/env bash
# 2단계 - v1 학습 (GPU 하나, 차례로)
#   ft-SAM v1 (약 20분): base/sam2_tiny 에서 시작, data/sheets_train 의 문제 구역, 8,000 iteration x batch 8
#                        -> runs/ft_sheets/model       (서버의 models/sam2_ft_problem)
#   D-FINE v1 (약 11분): base/dfine_nano_coco 에서 시작, 같은 그림의 문제 상자, 30 epoch x batch 16
#                        -> runs/dfine_sheets/model    (서버의 models/dfine_problem)
# 이미 있는 결과는 다시 만들지 않습니다.  GPU=0 ./2_train_v1.sh 처럼 GPU 를 고릅니다 (기본 1; 먼저 nvidia-smi 로 비었는지 확인).
set -e
cd "$(dirname "$(readlink -f "$0")")"
PY=${PY:-/home/user/Workspace/rppg_demo_server/env/bin/python}
GPU=${GPU:-1}
mkdir -p logs
if [ -e runs/ft_sheets ]; then
  echo "runs/ft_sheets 가 이미 있습니다 - 건너뜁니다"
else
  $PY -B scripts/train_sheets.py --name ft_sheets --gpu $GPU --style weak --iters 8000 \
      --train_set data/sheets_train --val data/sheets_val --probe data/sheets_probe > logs/ft_sheets.out 2>&1
  grep "mean IoU" logs/ft_sheets.out | tail -2
fi
if [ -e runs/dfine_sheets ]; then
  echo "runs/dfine_sheets 가 이미 있습니다 - 건너뜁니다"
else
  GPU=$GPU EPOCHS=30 $PY -B scripts/train_dfine.py > logs/dfine_sheets.out 2>&1
  tail -1 logs/dfine_sheets.out
fi
