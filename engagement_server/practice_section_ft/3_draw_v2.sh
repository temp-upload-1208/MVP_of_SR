#!/usr/bin/env bash
# 3단계 - v2 합성 데이터 그리기 (약 25분, CPU 32-36개)
#   scripts/synth_v2.py : 손에 들거나 휘어진 문제지 6,000장(학습) + 400장(검증)      -> data/sheets_v2_train, sheets_v2_val
#   scripts/screens.py  : 문제가 아닌 것(모니터, 화면 속 문서, 폰, 책상) 4,000 + 600장  -> data/screens_train, screens_val
#   고정 검증 표본      : data/none_val (문제 아님 800), data/mixed_val (화면 앞 문제지의 문제 300),
#                         data/sheets_v2_valfix (sheets_v2_val 에서 자른 400)
# 이미 있으면 그리지 않고 멈춥니다 (다시 그리려면 그 data/ 폴더를 먼저 다른 곳으로 옮기세요).
set -e
cd "$(dirname "$(readlink -f "$0")")"
DRAW=${DRAW:-/home/user/Workspace/studyrhythm_server/env/bin/python}
PY=${PY:-/home/user/Workspace/rppg_demo_server/env/bin/python}
for d in sheets_v2_train sheets_v2_val sheets_v2_valfix screens_train screens_val none_val mixed_val; do
  [ -e data/$d ] && { echo "data/$d 가 이미 있습니다 - 그리지 않습니다"; exit 1; }
done
mkdir -p logs data
{
  $DRAW scripts/synth_v2.py make data/sheets_v2_train 6000 2027 32
  $DRAW scripts/synth_v2.py make data/sheets_v2_val 400 99 32
} > logs/draw_v2_sheets.out 2>&1
{
  $DRAW scripts/screens.py make data/screens_train 4000 101 0.35 36
  $DRAW scripts/screens.py make data/screens_val 600 102 0.4 36
} > logs/draw_v2_screens.out 2>&1
{
  $DRAW scripts/sheets_data_v2.py none data/screens_val data/none_val 800 41
  $DRAW scripts/sheets_data_v2.py some data/screens_val data/mixed_val 300 42
} > logs/draw_v2_points.out 2>&1
(cd scripts && $PY -B sheets_data_v2.py problem ../data/sheets_v2_val ../data/sheets_v2_valfix 400 99) > logs/draw_v2_valfix.out 2>&1
cat logs/draw_v2_sheets.out logs/draw_v2_screens.out logs/draw_v2_points.out logs/draw_v2_valfix.out
