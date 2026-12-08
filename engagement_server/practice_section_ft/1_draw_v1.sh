#!/usr/bin/env bash
# 1단계 - v1 합성 데이터 그리기 (약 6분, CPU 36개)
#   책상 위에 놓인 가상 문제지 장면 4,000장(학습) + 500장(검증)을 그리고, 검증 · 확인용 고정 표본을 잘라 둡니다.
#   ft-SAM v1 과 D-FINE v1 이 배운 그림이고, v2 학습에도 섞여 쓰입니다.
# 이미 있으면 그리지 않고 멈춥니다 (다시 그리려면 그 data/ 폴더를 먼저 다른 곳으로 옮기세요).
set -e
cd "$(dirname "$(readlink -f "$0")")"
DRAW=${DRAW:-/home/user/Workspace/studyrhythm_server/env/bin/python}
for d in sheets_train sheets_val_scenes sheets_val sheets_probe; do
  [ -e data/$d ] && { echo "data/$d 가 이미 있습니다 - 그리지 않습니다"; exit 1; }
done
mkdir -p logs data
{
  $DRAW scripts/synth_sheet.py make data/sheets_train 4000 1 36
  $DRAW scripts/synth_sheet.py make data/sheets_val_scenes 500 2 36
  $DRAW scripts/sheets_data.py points data/sheets_val_scenes data/sheets_val 1000 31
  $DRAW scripts/sheets_data.py points data/sheets_train data/sheets_probe 300 33
} > logs/draw_v1.out 2>&1
cat logs/draw_v1.out
