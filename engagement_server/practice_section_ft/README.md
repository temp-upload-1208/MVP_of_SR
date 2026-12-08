# practice_section_ft — 문제 인식 모델 학습

StudyRhythm 추론 서버가 "시선이 놓인 문제"를 찾는 데 쓰는 **D-FINE nano**를 fine-tuning하는 폴더입니다. 서버의 `~/Workspace/practice_section_ft`에 놓이며, 저장소에는 코드만 있습니다. (같은 스크립트가 초기 프로토타입인 ft-SAM도 함께 학습합니다 — 아래 "MVP 범위 밖".)

## 실행 방법

- 명령은 서버에서 실행 · 스크립트의 경로는 `/home/user/Workspace` 기준
- 추론 서버의 파이썬 환경(`~/Workspace/rppg_demo_server/env`, 준비 방법은 `engagement_server/README.md`)이 먼저 있어야 함 — 그리기 · 학습에 사용

- 폴더 두기 (처음 한 번, 저장소를 받은 자리에서)

```bash
mkdir -p ~/Workspace/practice_section_ft
cp -r engagement_server/practice_section_ft/. ~/Workspace/practice_section_ft/
cd ~/Workspace/practice_section_ft
```

- 출발 모델 받기 (처음 한 번, 이때만 인터넷 사용 · 둘 다 Apache-2.0) — D-FINE nano가 MVP의 출발 모델. SAM 2.1 tiny는 학습 스크립트가 ft-SAM(프로토타입)을 먼저 학습하기 때문에 함께 필요

```bash
PY=~/Workspace/rppg_demo_server/env/bin/python
$PY -c "from huggingface_hub import snapshot_download as get; get('ustc-community/dfine-nano-coco', local_dir='base/dfine_nano_coco', allow_patterns=['*.json', '*.safetensors'])"
$PY -c "from huggingface_hub import snapshot_download as get; get('facebook/sam2.1-hiera-tiny', local_dir='base/sam2_tiny', allow_patterns=['*.json', '*.safetensors'])"
```

- 비어 있는 GPU 확인 — 아래 `GPU=` 뒤에 그 번호

```bash
nvidia-smi
```

- 합성 데이터 그리기 → 학습 (v1 → v2, 이미 있는 데이터 · 결과는 건너뜀). 각 학습 스크립트는 ft-SAM 다음에 D-FINE을 학습함

```bash
./1_draw_v1.sh            # 책상 위 문제지 4,000 + 500장 (약 6분, CPU)
GPU=0 ./2_train_v1.sh     # D-FINE v1: 30 epoch × batch 16 → runs/dfine_sheets/model (약 11분)
./3_draw_v2.sh            # 손에 든 문제지 6,000 + 400장, '문제 아님' 4,000 + 600장 (약 25분, CPU)
GPU=0 ./4_train_v2.sh     # D-FINE v2: v1에서 이어 12 epoch → 0.6 × v1 + 0.4 × v2 로 섞음 → runs/dfine_v2c/blends/a40 (약 9분)
```

- 추론 서버에 반영 — 같은 이름이 있으면 `<이름>.before-<날짜_시각>`으로 옮겨 둔 뒤 복사. 서버의 기본값은 `dfine_problem_v2`

```bash
./5_deploy.sh runs/dfine_v2c/blends/a40 dfine_problem_v2
./5_deploy.sh runs/dfine_sheets/model dfine_problem
```

- 바꾸지 않고 확인만

```bash
./5_deploy.sh --check runs/dfine_v2c/blends/a40 dfine_problem_v2
```

- 새 버전 학습 → 반영 (이름과 출발 모델 지정; ft-SAM 쪽 변수는 프로토타입용)

```bash
DFINE=dfine_v3 DFINE_FROM=runs/dfine_v2c/blends/a40 SAM=ft_v3 SAM_FROM=runs/ft_v2c/model GPU=0 ./4_train_v2.sh
./5_deploy.sh runs/dfine_v3/blends/a40 dfine_problem_v2
```

- 반영 뒤 스마트폰 앱을 다시 연결하면 새 모델 사용

## 핵심 기능

- **D-FINE 학습** — D-FINE-N(COCO 사전학습, Apache-2.0, NMS 없는 검출 모델 · 약 4M 파라미터)을 fine-tuning: 장면(640 × 640)에서 문제 · 지문의 상자를 찾는 모델
  - v1 (`scripts/train_dfine.py`): 책상 위 문제지 그림, 30 epoch × batch 16, 약한 augmentation(살짝 이동 · 확대, 밝기 · 대비, 노이즈, 가끔 흔들림 — 좌우 반전은 없음)
  - v2 (`scripts/train_dfine_v2c.py`): v1에서 이어서, 손에 든 문제지 6,000장 + v1 그림 1,500장 + '문제 아님' 800장, 12 epoch. 그림의 6 %는 읽을 수 없게 뭉개 '문제 없음'으로 학습
  - 섞기 (`scripts/blend_dfine.py`): v2만으로는 실제 장면에서 답을 너무 적게 내서, 가중치를 0.6 × v1 + 0.4 × v2로 섞은 것을 서버에 올림
  - 검증: 학습에 쓰지 않은 검증 그림에서 문제 안의 한 점을 "본 것"으로 치고, 그 점이 든 가장 확실한 상자가 정답 상자를 얼마나 덮는지(0.7 이상 적중)와 빈 곳에 낸 상자 수. v1 문제 검출 99.0 % (섞기 전)
- **합성 데이터 생성** — 가상 문제지 장면과 정답(상자 · 마스크)을 스크립트로 그림 (실제 시험 문제 · 실제 녹화는 쓰지 않음)
- **'문제 아님' 학습 (v2)** — 모니터 · 화면 속 문서 · 스마트폰 · 책상을 문제로 잡지 않도록 학습
- **서버 반영** — 학습한 모델을 서버 프로그램의 `models/`로 복사

## 아웃풋

| 자리 | 내용 |
|---|---|
| `data/` | 그린 합성 데이터 (묶음마다 `images/`, `masks/`, `index.json`) |
| `runs/<이름>/` | 학습 결과 — `model/`, `log.txt`, `metrics.json`, `examples.png` (D-FINE v2는 `epochs/`, `blends/`) |
| `logs/` | 그리기 · 학습의 출력, 반영 기록 |
| `~/Workspace/studyrhythm_server/models/<모델 이름>/` | `5_deploy.sh`가 복사한 것 — 서버가 실제로 쓰는 모델 |

## 레퍼런스와 데이터

- `reference/` — 가상 문제지의 구성을 잡을 때 참고한 실제 문제지의 출처와 이용 조건(`SOURCES.md`) — 학습 데이터가 아님. 한국산업인력공단 Q-Net의 공개 기출문제(공공누리 제1유형 + AI 학습용)만 썼고, 복제가 금지된 자료는 쓰지 않음
- 학습 데이터는 전부 스크립트가 그린 그림, 글은 지어낸 문장

## MVP 범위 밖의 코드 (초기 프로토타입)

- **ft-SAM 학습** — SAM 2.1 Hiera-Tiny를 "시선 지점이 속한 문제 구역(마스크)"을 자르도록 fine-tuning한 모델 (`scripts/train_sheets.py` v1, `scripts/train_v2.py` v2, 결과 `runs/ft_sheets` · `runs/ft_v2c`, 서버의 `models/sam2_ft_problem(_v2)`). **초기 프로토타입 단계의 코드이며 최종 MVP 범위에 포함하지 않습니다.** `2_train_v1.sh` · `4_train_v2.sh`가 D-FINE 앞에 함께 학습하므로 출발 모델(`base/sam2_tiny`)은 받아 두어야 하고, `5_deploy.sh`의 `sam2_ft_problem*` 이름은 그 모델을 올릴 때의 것입니다. (그린 검증 그림 기준 평균 IoU 0.979)

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `1_draw_v1.sh` … `5_deploy.sh` | 실행 스크립트 (위의 순서) |
| `scripts/` | 그리기(`synth_sheet.py` · `synth_v2.py` · `screens.py`), 표본 만들기(`sheets_data*.py`), D-FINE 학습(`train_dfine.py` · `train_dfine_v2c.py`), 모델 섞기(`blend_dfine.py`), ft-SAM 학습(`train_sheets.py` · `train_v2.py` — 범위 밖) |
| `reference/` | 레퍼런스의 출처 (`SOURCES.md`) |
| `base/` · `data/` · `runs/` · `logs/` | 출발 모델 · 데이터 · 학습 결과 · 기록 (git에는 없음) |
