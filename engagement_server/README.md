# engagement_server — StudyRhythm의 자체 추론 서버

GPU가 있는 Linux 서버에 놓이는 두 폴더입니다. 스마트폰 앱이 무거운 모델 둘 — 문제 영역 인식(D-FINE nano)과 리포트 생성(Qwen3.5-9B) — 을 여기에 맡깁니다. 외부 유료 API는 쓰지 않고, 실행 중 인터넷을 쓰지 않습니다.

| 폴더 | 서버에서의 자리 | 하는 일 |
|---|---|---|
| `studyrhythm_server/` | `~/Workspace/studyrhythm_server` | 추론 서버 프로그램 (문제 영역 인식 · 시선 판정 · 리포트 생성) |
| `practice_section_ft/` | `~/Workspace/practice_section_ft` | 문제 인식 모델(D-FINE nano) 학습 |

## 실행 방법

- 명령은 서버에서, 저장소를 받은 자리에서 실행 · 스크립트의 경로는 `/home/user/Workspace` 기준
- 공용 파이썬 환경 `~/Workspace/rppg_demo_server/env`가 먼저 있어야 함 — 서버 프로그램이 이 경로의 PyTorch · transformers를 빌려 씀 (폴더 이름은 코드에 적힌 그대로이며, 이 저장소에는 그 환경을 만드는 스크립트가 들어 있지 않음 → 아래 명령으로 직접 준비)

```bash
# PyTorch(CUDA) · numpy · opencv가 있는 파이썬을 <파이썬 경로>에 지정
mkdir -p ~/Workspace/rppg_demo_server
<파이썬 경로> -m venv --system-site-packages ~/Workspace/rppg_demo_server/env
~/Workspace/rppg_demo_server/env/bin/python -m pip install transformers accelerate safetensors tokenizers huggingface_hub
~/Workspace/rppg_demo_server/env/bin/python -m pip install --no-deps monai timm
```

- 프로그램 두기 (처음 한 번)

```bash
mkdir -p ~/Workspace/studyrhythm_server
cp -r engagement_server/studyrhythm_server/. ~/Workspace/studyrhythm_server/
```

- 파이썬 환경 만들기 (처음 한 번)

```bash
cd ~/Workspace/studyrhythm_server
bash setup.sh
```

- 다른 파이썬을 빌려 쓸 때

```bash
STUDYRHYTHM_BASE=<파이썬 경로> bash setup.sh
```

- 모델 두기 (처음 한 번) — `models/` 아래, 폴더 이름은 `models.txt` 그대로

```bash
cat models.txt
```

| `models/` 아래 이름 | 모델 | 역할 |
|---|---|---|
| `dfine_problem_v2` (·`dfine_problem`) | D-FINE nano, 직접 fine-tuning | **MVP: 문제 영역 인식** — `practice_section_ft/`에서 학습해 `5_deploy.sh`로 복사 |
| `qwen3_5_9b` | Qwen3.5-9B (`Qwen/Qwen3.5-9B`, Apache-2.0) | **MVP: 리포트 생성** — Hugging Face에서 한 번 받아 둠 (이때만 인터넷 사용) |
| `ocr` | PP-OCRv5 mobile (PaddleOCR, Apache-2.0)의 ONNX, RapidOCR 배포본 | 선택 사항 — 없어도 작업자가 뜸. D-FINE 방식의 판정에서는 부르지 않음. 인식 방식 OCR · SAM · ft-SAM(범위 밖)과, 문제 분석 보기를 켰을 때 문제 사진의 글을 읽는 데만 씀 |
| `sam2_tiny` | SAM 2.1 Hiera-Tiny (`facebook/sam2.1-hiera-tiny`, Apache-2.0) | 인식 방식 SAM · ft-SAM의 종이 판별. 기본값인 D-FINE 방식에서는 묻지 않음 |
| `sam2_ft_problem`, `sam2_ft_problem_v2`, `deblur_nafnet` | ft-SAM, NAFNet | MVP 범위 밖 (아래) — 없어도 됨 |

- 접속 허용 (처음 한 번) — 스마트폰 앱의 [설정] → [키 복사]로 얻은 한 줄을 추가 (SSH 포트 8022)

```bash
nano ~/.ssh/authorized_keys
```

- 스마트폰 앱용 호스트 키 (PC에서) — 주소 뒤의 `종류 키`를 `engagement_demo_phone/.env`에 적고 앱 빌드

```powershell
ssh-keyscan -p 8022 <서버 주소>
```

- 실행 — 따로 띄울 것 없음. 앱이 연결할 때마다 SSH로 `run.sh`가 판정 작업자(`worker.py`)를, `run.sh llm gpu1`이 언어 모델(`vlm.py`)을 시작하고, 연결이 끊기면 종료
- 문제 인식 모델 학습 → `practice_section_ft/README.md`

## 핵심 기능 (studyrhythm_server)

- **문제 영역 인식** — D-FINE nano(`detector.py`)가 글라스 장면(640 × 640)에서 문제 · 지문 상자를 찾고, 시선이 든 가장 확실한 상자를 지금 풀고 있는 문제로 삼음. D-FINE 방식에서는 글줄 위치를 찾거나 글을 읽지 않고(`ocr.py`를 부르지 않음), `paper.py`(SAM 2.1 tiny — 종이 판별)도 묻지 않음. 판정의 흐름은 `judging.py` · `reading.py` · `target.py`
- **시선 판정** — 앱이 0.2초마다 보내는 장면과 시선에 "시선이 문제 위에 있는가"를 답함 → 앱 몰입도의 절반(문제 위 시선 비율)
- **AI 학습 리포트** — `vlm.py`의 Qwen3.5-9B가 앱이 문장으로 보낸 세션 통계(순공시간 · 집중 비율 · 집중 · 저하 · 이탈 구간 등)를 읽고 오늘의 학습 요약 / 집중 패턴 진단 / 다음 학습을 위한 제안을 씀. 사진은 받지 않음
- **필요할 때만 실행** — 스마트폰 앱이 SSH로 `run.sh`를 실행하고 그 연결로 통신 (열린 포트 · HTTP · 상시 프로세스 없음). 앱이 사라지면 작업자가 스스로 끝나 GPU를 비움
- **오프라인 동작** — 실행 중 인터넷에서 받거나 보내는 것 없음 (모델은 모두 `models/`의 파일)

## 아웃풋

- 판정 결과 · 리포트 글 → 연결한 앱으로 돌려보냄
- 서버에 남는 것 → `logs/` (판정 기록 `looks_*.csv`, `worker.log`, `vlm.log` — 숫자와 시각만, 사진이나 리포트 내용은 남기지 않음)

## MVP 범위 밖의 코드 (초기 프로토타입)

다음은 이 폴더에 남아 있지만 **초기 프로토타입 단계의 코드이며, 최종 MVP 범위에 포함하지 않습니다.**

- **문제 캡처** — 몰입도가 떨어진 문제의 사진을 잘라 두고 문제 텍스트를 읽어 앱으로 보냄: `judging.py`의 `final` · `sight`, `reading.py`의 캡처 · 텍스트 읽기, `film.py` · `flat.py` · `blocks.py`. 앱 설정의 "문제 분석 보기"가 기본 꺼짐이라 서버도 기본으로는 문제 사진을 캡처하지 않음(문제 영역 인식과 시선 판정은 그대로 동작). 앱에서 켜야 캡처함
- **종이 판별** — 시선이 놓인 면이 종이인지 가려 화면 위의 글을 거르던 보조 모델(SAM 2.1 tiny): `paper.py`, `models/sam2_tiny`. 인식 방식 SAM · ft-SAM에서만 묻고, D-FINE 방식에서는 묻지 않음
- **ft-SAM** — SAM 2.1 Hiera-Tiny를 문제 구역(마스크) 자르기로 fine-tuning한 모델: `cutter.py`, `models/sam2_ft_problem(_v2)`. 모델 폴더가 있으면 작업자 시작 때 올라가지만, 기본값인 D-FINE 방식에서는 쓰지 않음
- **OCR 인식 방식** — `ocr.py`를 문제 구분의 주역으로 쓰던 초기 방식 (앱 설정 "인식 방식"의 OCR · 규칙기반). D-FINE 방식에서는 `ocr.py`를 부르지 않음 — 문제 분석 보기를 켰을 때 문제 사진의 글을 읽는 데만 씀
- **문제 사진을 읽는 언어 모델 입력** — `vlm.py`의 사진(`images`) 처리. Qwen3.5-9B는 사진도 읽을 수 있지만, MVP의 AI 학습 리포트는 통계 문장만 보냄
- **`models.txt`의 `deblur_nafnet`** — 흔들림 보정에 써 보고 뺀 모델. 코드에서 더 부르지 않음
