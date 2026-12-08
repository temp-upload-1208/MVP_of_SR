#!/usr/bin/env bash
# 5단계 - 학습한 모델을 서버 프로그램이 쓰게 하기
#   서버 프로그램(~/Workspace/studyrhythm_server)은 이 폴더를 읽지 않고, 자기 models/ 아래의 복사본만 읽습니다.
#   이 스크립트가 그 복사를 합니다. 같은 이름이 서버에 있으면 <이름>.before-<날짜_시각> 으로 옮겨 두고 복사합니다.
#
#   ./5_deploy.sh --check <모델 폴더> <서버의 모델 이름>     바꾸지 않고, 무엇이 바뀔지만 보여 줌
#   ./5_deploy.sh <모델 폴더> <서버의 모델 이름>
#
#   지금 서버에 있는 것은 이렇게 올린 것입니다:
#     ./5_deploy.sh runs/ft_sheets/model        sam2_ft_problem        (ft-SAM v1)
#     ./5_deploy.sh runs/dfine_sheets/model     dfine_problem          (D-FINE v1)
#     ./5_deploy.sh runs/ft_v2c/model           sam2_ft_problem_v2     (ft-SAM v2)
#     ./5_deploy.sh runs/dfine_v2c/blends/a40   dfine_problem_v2       (D-FINE v2)
set -e
cd "$(dirname "$(readlink -f "$0")")"
CHECK=""
[ "$1" = "--check" ] && { CHECK=1; shift; }
SRC=$1
NAME=$2
MODELS=${MODELS:-/home/user/Workspace/studyrhythm_server/models}
[ -n "$SRC" ] && [ -n "$NAME" ] || { sed -n '2,13p' "$0"; exit 1; }
[ -f "$SRC/model.safetensors" ] && [ -f "$SRC/config.json" ] || { echo "모델 폴더가 아닙니다 (config.json, model.safetensors): $SRC"; exit 1; }
echo "$NAME" | grep -qE '^(sam2_ft_problem|dfine_problem)(_v[2-9])?$' || {
  echo "서버가 아는 이름이 아닙니다: $NAME  (sam2_ft_problem, dfine_problem, 또는 그 뒤에 _v2 ... _v9)"; exit 1; }
case "$NAME" in dfine_*) [ -f "$SRC/preprocessor_config.json" ] || { echo "D-FINE 모델에는 preprocessor_config.json 도 있어야 합니다: $SRC"; exit 1; };; esac
new=$(sha256sum "$SRC/model.safetensors" | cut -c1-16)
old="없음"
[ -f "$MODELS/$NAME/model.safetensors" ] && old=$(sha256sum "$MODELS/$NAME/model.safetensors" | cut -c1-16)
echo "$SRC ($new) -> $MODELS/$NAME (지금: $old)"
[ "$new" = "$old" ] && { echo "이미 같은 모델입니다 - 할 일이 없습니다"; exit 0; }
[ -n "$CHECK" ] && { echo "(확인만 했습니다 - 바뀐 것 없음)"; exit 0; }
[ -d "$MODELS/$NAME" ] && mv "$MODELS/$NAME" "$MODELS/$NAME.before-$(date +%Y%m%d_%H%M)"
mkdir -p "$MODELS/$NAME"
cp "$SRC/config.json" "$SRC/model.safetensors" "$MODELS/$NAME/"
[ -f "$SRC/preprocessor_config.json" ] && cp "$SRC/preprocessor_config.json" "$MODELS/$NAME/"
mkdir -p logs
echo "$(date '+%Y-%m-%d %H:%M')  $SRC ($new) -> $MODELS/$NAME (그전: $old)" >> logs/deployed.log
echo "복사했습니다. PC 프로그램이나 폰 앱을 다시 연결하면(서버 작업자가 새로 시작되면) 이 모델을 읽습니다."
