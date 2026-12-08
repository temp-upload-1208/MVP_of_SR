# StudyRhythm — 학습 몰입도 추정 MVP (스마트폰 앱 + 자체 추론 서버)

> 공부한 시간이 아니라, 집중한 시간을 기록합니다.

AI 글라스(Pupil Labs Neon)를 쓰고 공부하는 동안 **지금 얼마나 몰입해 있는지**를 실시간으로 추정하고, 끝나면 집중이 언제 · 어떻게 끊겼는지를 학습 통계와 리포트로 보여 주는 MVP입니다. AI 모델은 모두 사용자가 직접 두는 추론 서버에서 돌고, 외부 유료 API는 쓰지 않습니다.

## 구성

| 구성 | 폴더 | 하는 일 |
|---|---|---|
| **스마트폰 앱** (Android) | `engagement_demo_phone/` | 글라스의 장면 · 시선 · 눈 깜빡임을 받아 몰입도를 계산하고, 학습 통계와 AI 학습 리포트를 보여 줌 |
| **자체 추론 서버** (Linux · GPU) | `engagement_server/` | 문제 영역 인식(D-FINE nano)과 리포트 생성(Qwen3.5-9B) — 앱이 SSH로 실행해 씀 |

- **기기**: Pupil Labs Neon — 글라스를 꽂은 스마트폰에서 Neon Companion 앱과 함께 실행
- **외부 유료 API 없음**: 앱과 서버는 같은 망 안에서만 통신하고, 실행 중 인터넷에서 받거나 보내는 것이 없음

## 작동 시연 영상

이 MVP는 AI 글라스(Pupil Labs Neon)와 GPU 추론 서버가 있어야 돌아가므로, 실제 기기로 작동하는 모습을 녹화한 영상을 함께 둡니다.

- **몰입도 추정 데모 영상** (mp4, 약 94 MB) → [releases/download/v1.0-mvp/demo_engagement_estimation_20261208.mp4](https://github.com/temp-upload-1208/MVP_of_SR/releases/download/v1.0-mvp/demo_engagement_estimation_20261208.mp4) — 저장소의 [Releases](https://github.com/temp-upload-1208/MVP_of_SR/releases) 페이지에서도 받을 수 있음

## 핵심 기능

1. **타이머 조작 없는 순공시간 자동 측정** — 글라스를 쓰면 세션이 저절로 시작되고, 집중한 시간만 순공시간으로 쌓임
2. **집중 · 저하 · 이탈 구간별 학습 통계** — 총 공부 시간, 순공시간, 집중 비율, 최장 집중, 집중 중단 횟수, 저하 · 이탈 시간, 몰입도 변화 그래프
3. **학습 리포트** — 오늘의 학습 요약 / 집중 패턴 진단 / 다음 학습을 위한 제안

## 적용 AI

| | 모델 | 어디서 | 하는 일 |
|---|---|---|---|
| ① 몰입도 추정 | 자체 모델 (릿지 회귀) | 앱 | 시선 · 눈 깜빡임 특징 6개 → 몰입도 0~1 |
| ② 문제 영역 인식 | D-FINE nano (직접 fine-tuning) | 서버 | 글라스 장면에서 문제 상자를 찾아, 시선이 문제 위에 있는지 판단 |
| ③ 리포트 생성 | Qwen3.5-9B | 서버 | 세션 통계를 읽고 리포트 문장을 씀 |

### ① 몰입도 추정 (앱: `core/Features.kt`, `core/Live.kt`, `core/Tracker.kt`)

- 특징 6개: 시선 분산, 시선 고정(fixation) 평균 길이, 단속 운동(saccade) 빈도, 눈 깜빡임 빈도, 깜빡임 평균 길이, 눈 감은 비율
- 5초마다 직전 30초 창에서 계산하고, 착용자 본인의 창(30초마다 하나씩 쌓임)을 기준으로 정규화 — 처음 약 2분(창 4개)이 쌓인 뒤부터 모델 점수가 들어옴
- 모델 점수와 **문제 위 시선** 비율을 50:50으로 결합해 최종 몰입도. **집중 기준 0.70**, 기준 미만이 60초 이하면 **저하**, 60초를 넘으면 **이탈**
- 모델은 릿지 회귀 하나(계수는 `core/ModelData.kt`). 문제 위 시선 쪽은 시선이 문제 위에 머문 시간에 따라 로그 곡선으로 오르내리는 규칙

### ② 문제 영역 인식 (서버: `studyrhythm_server/detector.py`)

- D-FINE nano(COCO 사전학습 `ustc-community/dfine-nano-coco`, Apache-2.0)를 합성 문제지로 직접 fine-tuning — 아래 "문제 인식 AI"
- 장면(640 × 640)에서 문제 · 지문 상자를 찾고, 시선이 든 가장 확실한 상자를 "지금 풀고 있는 문제"로 삼음
- 현재 서버 코드는 D-FINE 앞뒤로 보조 처리 둘을 함께 돌림: SAM 2.1 Hiera-Tiny(`facebook/sam2.1-hiera-tiny`, 시선이 놓인 면이 종이인지 판별)와 PP-OCRv5(글줄 위치). 문제 상자 자체는 D-FINE이 정함

### ③ 리포트 생성 (서버: `studyrhythm_server/vlm.py`)

- Qwen3.5-9B(`Qwen/Qwen3.5-9B`, Apache-2.0, 서버 디스크에 둔 가중치)가 앱이 문장으로 적어 보낸 세션 통계를 읽고 세 항목을 씀. 사진은 보내지 않음
- 서버가 없거나 늦으면 같은 통계를 규칙으로 쓴 리포트를 대신 보여 줌

## 프로세스

### 큰 흐름

![전체 흐름](docs/overview.png)

1. **착용 · 연결** — AI 글라스(Pupil Labs Neon)를 쓰고 스마트폰 앱에서 연동
2. **실시간 수집** — 글라스가 보는 장면과 눈의 움직임(시선 · 깜빡임) 수신
3. **몰입 판단** — 눈 특징 6개의 모델 점수 + 시선이 문제 위에 있는지(D-FINE) → 몰입도(0~1), 집중 · 저하 · 이탈
4. **기록** — 순공시간 누적, 집중 · 저하 · 이탈 구간을 시간 흐름으로 기록
5. **분석 · 리포트** — 학습 통계와 AI 학습 리포트(요약 · 진단 · 제안)

### 화면으로 보는 흐름

![스마트폰 앱의 흐름](docs/flow_phone.jpg)

## 디렉토리

```
StudyRhythm/
├─ README.md                    이 문서
├─ engagement_demo_phone/       스마트폰 앱 — 소스와 apk 빌드, 스마트폰 화면 보기
│  ├─ StudyRhythm/                 Android Studio 프로젝트 (Kotlin)
│  ├─ .env.example                 주소 · 서버 키의 빈 양식 (.env 로 복사해 채움)
│  └─ tools/
├─ engagement_server/           자체 추론 서버
│  ├─ studyrhythm_server/          서버 프로그램 (문제 영역 인식 · 리포트 생성)
│  └─ practice_section_ft/         문제 인식 모델(D-FINE nano) 학습
├─ docs/                        이 문서의 그림
│
├─ StudyRhythm.apk              실행파일은 빌드하면 이 자리(최상위)에 놓임 — git에는 없음
└─ smartphone_screen.exe        스마트폰 화면을 PC 창으로
```

- 폴더마다의 설명 → 각 폴더의 `README.md` (실행 방법 · 핵심 기능 · 아웃풋)

## 실행 방법

- 빌드용 PC의 명령은 PowerShell, 서버 쪽 명령은 bash · 각 블록은 저장소 최상위에서 시작
- 저장소에는 소스만 있음 → 모델 파일 · 실행파일 · 빌드 도구는 아래 순서에서 받거나 만듦

- 저장소 받기

```powershell
git clone <이 저장소의 주소>
cd StudyRhythm
```

- 추론 서버 준비 (서버에서 · 이미 준비된 서버를 쓰면 생략) — 파이썬 환경과 모델 두기는 `engagement_server/README.md`

```bash
mkdir -p ~/Workspace/studyrhythm_server
cp -r engagement_server/studyrhythm_server/. ~/Workspace/studyrhythm_server/
bash ~/Workspace/studyrhythm_server/setup.sh
```

- 주소 · 서버 호스트 키 입력 (처음 한 번) — `.env.example`을 `.env`로 복사해 빈 칸 채우기 (호스트 키 = `ssh-keyscan`이 내는 주소 뒤의 `종류 키`, 채운 `.env`는 git에 올라가지 않음)

```powershell
ssh-keyscan -p 8022 <추론 서버 IP>
cd engagement_demo_phone
copy .env.example .env
notepad .env
cd ..
```

- 스마트폰 앱 — 빌드 도구 받기 (처음 한 번, Git Bash에서)

```bash
bash engagement_demo_phone/_tools/setup.sh
```

- 스마트폰 앱 — apk 생성 · 설치 (결과: 최상위의 `StudyRhythm.apk`, 스마트폰은 USB 디버깅을 켜고 PC에 USB로 연결)

```powershell
cd engagement_demo_phone
.\build.cmd
_tools\android-sdk\platform-tools\adb.exe install -r StudyRhythm.apk
cd ..
```

- 스마트폰 앱 — 서버에 스마트폰 키 등록 (처음 한 번)

```
앱의 [설정] → [키 복사] → 복사된 한 줄을 추론 서버의 ~/.ssh/authorized_keys 에 추가
```

- 글라스 연결 · 사용 순서 (자세한 순서는 `engagement_demo_phone/README.md`)

```
1. 어댑터(USB-C 멀티포트)에 랜선 · 글라스 · 스마트폰 연결
2. 스마트폰에서 Neon Companion 앱 실행 → 글라스 인식 확인
3. StudyRhythm에서 [AI 글라스 연동] 누르기 → 글라스 장면과 시선 표시
4. 글라스를 쓰면 세션이 저절로 시작 → [메인]에서 몰입 상태 확인
5. 끝나면 [분석하기] 탭 → 학습 통계와 AI 학습 리포트
```

## 아웃풋

- **스마트폰 앱** — 학습 통계와 리포트는 앱 화면에 표시 (영상 · 시선은 스마트폰에 저장하지 않음)
- **실행파일** — 빌드하면 저장소 최상위에 생성 (`StudyRhythm.apk`, `smartphone_screen.exe`)

## 문제 인식 AI

몰입 판단의 한 축은 "시선이 지금 문제 위에 있는가"입니다. 글라스의 장면에서 문제 하나하나의 상자를 찾기 위해, 공개된 검출 모델 **D-FINE nano**를 직접 fine-tuning해서 씁니다.

| 프로그램에서의 이름 | 원래 모델 | 하는 일 |
|---|---|---|
| **D-FINE** | **D-FINE-N (nano)**, COCO 사전학습 (`ustc-community/dfine-nano-coco`, Apache-2.0) — NMS 없는 실시간 객체 검출 모델, 약 4M 파라미터 | 장면(640 × 640)에서 문제 · 지문의 상자를 찾음. 시선이 든 가장 확실한 상자가 "지금 풀고 있는 문제" |

### 학습 과정

1. **레퍼런스 수집** — 법적으로 문제가 없는 실제 문제지 사용: 한국산업인력공단 Q-Net의 공개 기출문제 (공공누리 제1유형, AI 학습용 이용 허용). 복제가 금지된 자료는 쓰지 않음
2. **합성 데이터 생성** — 레퍼런스에서 문제 하나의 구성(발문 · 자료 상자 · 보기 · 표 · 그림 · 선지)을 보고, 같은 구성의 가상 문제지를 스크립트로 그림. 글은 지어낸 문장, 정답(상자)은 그릴 때 함께 생성. 실제 시험 문제 · 실제 녹화는 학습 데이터에 없음
3. **fine-tuning** — v1: 책상 위 문제지 4,000장, 30 epoch × batch 16 → v2: v1에서 이어서, 손에 든 문제지 6,000장 + v1 그림 1,500장 + '문제 아님'(모니터 · 화면 속 문서 · 스마트폰 · 책상) 800장, 12 epoch. v2만으로는 실제 장면에서 답을 적게 내서 0.6 × v1 + 0.4 × v2로 가중치를 섞은 것이 서버의 `dfine_problem_v2`. 그린 검증 그림 기준 문제 검출 99.0 % (v1, 섞기 전)

### 학습은 어디서, 어떻게

- **어디서** → 추론 서버(GPU)의 `~/Workspace/practice_section_ft` (저장소의 `engagement_server/practice_section_ft/`가 그 코드)
- **어떻게** → 그 폴더 안에서 차례로 실행 (출발 모델 받기부터 반영까지의 전체 순서는 `engagement_server/practice_section_ft/README.md`)

```bash
./1_draw_v1.sh        # 합성 데이터 그리기: 책상 위 문제지
./2_train_v1.sh       # D-FINE v1 학습 (초기 프로토타입인 ft-SAM v1도 함께 학습됨)
./3_draw_v2.sh        # 합성 데이터 그리기: 손에 든 문제지, 문제가 아닌 것
./4_train_v2.sh       # D-FINE v2 학습 + v1과 섞기 (ft-SAM v2도 함께)
./5_deploy.sh runs/dfine_v2c/blends/a40 dfine_problem_v2     # 서버 프로그램의 models/ 로 복사
```

- 학습만으로는 프로그램이 바뀌지 않음 → `5_deploy.sh`로 서버의 `models/`에 복사한 뒤 앱을 다시 연결

## MVP 범위 밖의 코드 (초기 프로토타입)

다음은 저장소에 남아 있지만 **초기 프로토타입 단계의 코드이며, 최종 MVP 범위에 포함하지 않습니다.** 지우지 않고 그대로 두었고, 기본 동작과의 관계를 함께 적습니다.

| 기능 | 코드가 있는 곳 | 기본 동작과의 관계 |
|---|---|---|
| **문제 캡처와 문제별 AI 분석** ([문제 분석] 탭) — 몰입도가 떨어진 문제의 사진을 서버가 잘라 두고, 언어 모델이 그 사진을 보고 유형을 분석 | 앱 `core/Problems.kt`, `core/Coach.kt`의 문제 분석 부분, 서버 `judging.py` · `reading.py`의 캡처 부분, `film.py` · `flat.py` · `blocks.py` | 앱 설정의 **문제 분석 보기**가 기본 켜짐이라, 끄지 않으면 캡처와 탭이 동작함. 설정에서 끄면 탭도 캡처도 사라지고 MVP 기능만 남음 |
| **ft-SAM** — SAM 2.1 Hiera-Tiny를 문제 구역(마스크) 자르기로 fine-tuning한 모델 | 서버 `cutter.py`, `practice_section_ft/`의 ft-SAM 학습 (`train_sheets.py`, `train_v2.py`) | 설정 "인식 방식"의 선택지로 남아 있고 학습 스크립트가 D-FINE과 함께 학습하지만, 기본값과 MVP는 D-FINE |
| **OCR 인식 방식** — 글줄 위치만으로 문제를 가르던 초기 방식 | 앱 설정 "인식 방식"의 OCR · 규칙기반 | 선택지로만 남아 있음 (`ocr.py` 자체는 위 ②의 보조 처리로 아직 쓰임) |
| **문제 사진을 읽는 언어 모델 입력** | 서버 `vlm.py`의 사진 처리, 앱 `Writer.kt`의 `pictures` | 문제 분석 리포트에서만 쓰임. MVP의 AI 학습 리포트는 통계 문장만 보냄 |
| 그 밖 | `build.cmd lean`(서버 없이 눈 특징만으로 재는 실험용 빌드), 서버 `models.txt`의 `deblur_nafnet`(쓰지 않는 모델) | 기본 빌드 · 기본 동작에 들어가지 않음 |
