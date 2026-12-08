#!/usr/bin/env bash
# 4단계 - v2 학습: 지금 서버에서 쓰는 두 모델 (GPU 하나, 차례로)
#   ft-SAM v2 (약 13분): v1 (runs/ft_sheets/model) 에서 이어서, 5,000 iteration x batch 8
#       문제 표본 = sheets_v2_train 75 % + sheets_train 25 %
#       표본의 8 % 는 '문제 아님' (screens_train 90 % + sheets_train 의 문제 밖 10 %): 그런 곳에서는 아무것도 내지 않게
#       -> runs/ft_v2c/model                        (서버의 models/sam2_ft_problem_v2)
#   D-FINE v2 (약 9분): v1 (runs/dfine_sheets/model) 에서 이어서, 12 epoch x batch 16
#       그림 = sheets_v2_train 6,000 + sheets_train 1,500 + screens_train 800, 6 % 는 읽을 수 없게 뭉개 '없음'으로
#       -> runs/dfine_v2c/epochs/e12 (= model)
#       그 모델만으로는 실제 장면에서 답을 너무 적게 내서 v1 과 섞습니다: 0.6 x v1 + 0.4 x e12
#       -> runs/dfine_v2c/blends/a40                (서버의 models/dfine_problem_v2)
# 이미 있는 결과는 다시 만들지 않습니다. 이름과 출발 모델을 바꾸면 새 결과 폴더에 학습합니다 (README 의 '새 버전'):
#   SAM=ft_v3 SAM_FROM=runs/ft_v2c/model DFINE=dfine_v3 DFINE_FROM=runs/dfine_v2c/blends/a40 ./4_train_v2.sh
# GPU=0 ./4_train_v2.sh 처럼 GPU 를 고릅니다 (기본 1; 먼저 nvidia-smi 로 비었는지 확인).
set -e
cd "$(dirname "$(readlink -f "$0")")"
HERE=$PWD
PY=${PY:-/home/user/Workspace/rppg_demo_server/env/bin/python}
GPU=${GPU:-1}
SAM=${SAM:-ft_v2c}
SAM_FROM=${SAM_FROM:-runs/ft_sheets/model}
DFINE=${DFINE:-dfine_v2c}
DFINE_FROM=${DFINE_FROM:-runs/dfine_sheets/model}
BLEND=${BLEND:-0.40}                    # 섞는 정도: 0 = 출발 모델 그대로, 1 = 새로 배운 것 그대로
mkdir -p logs
if [ -e runs/$SAM ]; then
  echo "runs/$SAM 가 이미 있습니다 - 건너뜁니다"
else
  $PY -B scripts/train_v2.py --name $SAM --gpu $GPU --iters 5000 --warmup 200 --negative 0.08 --style weak \
      --model $SAM_FROM --positives data/sheets_v2_train:0.75,data/sheets_train:0.25 \
      --val data/sheets_v2_valfix --probe data/sheets_val > logs/$SAM.out 2>&1
  grep -E "mean IoU|refuses" logs/$SAM.out | tail -4
fi
if [ -e runs/$DFINE ]; then
  echo "runs/$DFINE 가 이미 있습니다 - 건너뜁니다"
else
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU GPU=0 EPOCHS=12 MODEL=$HERE/$DFINE_FROM OUT=$HERE/runs/$DFINE \
      $PY -B scripts/train_dfine_v2c.py > logs/$DFINE.out 2>&1
  tail -2 logs/$DFINE.out | cut -c1-300
  $PY -B scripts/blend_dfine.py $DFINE_FROM runs/$DFINE/epochs/e12 $BLEND \
      runs/$DFINE/blends/a$(awk "BEGIN { printf \"%.0f\", $BLEND * 100 }")
fi
