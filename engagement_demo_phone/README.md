# StudyRhythm — 스마트폰 앱 (Android)

AI 글라스(Pupil Labs Neon)를 꽂은 스마트폰에서 지금의 몰입 상태를 보고, 측정이 끝나면 학습 통계와 AI 학습 리포트를 보는 Android 앱입니다. 몰입도는 앱이 직접 계산하고(릿지 회귀), 문제 영역 인식(D-FINE nano)과 리포트 생성(Qwen3.5-9B)은 자체 추론 서버(`engagement_server/`)에 맡깁니다. 외부 유료 API는 쓰지 않습니다.

## 실행 방법

- 명령은 이 폴더에서 실행 (PowerShell) · 경로에 한글이 없는 자리 권장

- 빌드 도구 받기 (처음 한 번, Git Bash에서) — 스마트폰 화면 도구(scrcpy)만 받을 때는 끝에 ` scrcpy`

```bash
bash _tools/setup.sh
```

- 서버 호스트 키 확인 (처음 한 번) — 주소 뒤의 `종류 키`를 다음 단계의 `.env`에 입력

```powershell
ssh-keyscan -p 8022 <추론 서버 IP>
```

- 주소 · 호스트 키 입력 (처음 한 번) — 빈 양식 `.env.example`을 `.env`로 복사해 빈 칸 채우기 (비어 있으면 빌드가 멈춤)

```powershell
copy .env.example .env
notepad .env
```

- apk 생성 — 결과: `StudyRhythm.apk` (이 폴더와 저장소 최상위)

```powershell
.\build.cmd
```

- 스마트폰에 설치 — 개발자 옵션의 USB 디버깅을 켜고 PC에 USB로 연결

```powershell
_tools\android-sdk\platform-tools\adb.exe install -r StudyRhythm.apk
```

- 서버에 스마트폰 키 등록 (처음 한 번)

```
앱의 [설정] → [키 복사] → 복사된 한 줄을 추론 서버의 ~/.ssh/authorized_keys 에 추가
```

- 글라스 연결 ① 스마트폰 화면 보기 실행파일 생성 (처음 한 번) — 결과: 저장소 최상위의 `smartphone_screen.exe`

```powershell
.\build_screen.cmd
```

- 글라스 연결 ② 스마트폰의 adb 열기 (스마트폰을 다시 켤 때마다 한 번) — USB 디버깅을 켠 스마트폰을 PC에 USB로 꽂고 실행, 끝나면 USB 분리

```powershell
.\adb_tcpip.cmd
```

- 글라스 연결 ③ 기기 연결 · 고정 IP

```
1. 랜선 - PC가 꽂힌 것과 같은 허브에서 어댑터로 연결 (PC와 같은 망)
2. 어댑터(USB-C 멀티포트)에 랜선 · 글라스 · 스마트폰 연결
3. 스마트폰의 이더넷 설정에서 고정 IP 입력 (삼성: 설정 → 연결 → 기타 연결 설정 → 이더넷)
   · IP 주소 · 넷마스크 · 게이트웨이 · DNS 네 칸 모두 입력
   · [저장]이 눌리지 않으면 이더넷 스위치를 끈 상태에서 입력
4. 그 고정 IP = .env 의 PHONE_IP (다르면 .env 를 고침)
```

- 글라스 연결 ④ 스마트폰 ↔ PC 통신 확인 — 스마트폰 화면이 PC 창에 뜨면 정상 (글라스는 이것이 된 다음)

```powershell
..\smartphone_screen.exe
```

- 글라스 연결 ⑤ 글라스 받기 · 사용 순서

```
1. 스마트폰에서 Neon Companion 앱 실행 → 글라스 인식 확인
2. StudyRhythm에서 [AI 글라스 연동] 누르기 → 글라스 장면과 시선 표시
3. 글라스를 쓰면 세션이 저절로 시작 → [메인]에서 몰입 상태 확인
4. 끝나면 [분석하기] 탭 → 학습 통계와 AI 학습 리포트
```

- 스마트폰 화면 보기 (언제든) — 최상위의 `smartphone_screen.exe` 더블클릭, 또는 아래 명령 (둘째 줄은 실행파일 없이)

```powershell
..\smartphone_screen.exe
.\phone_screen.cmd
```

## 핵심 기능

- **메인** — 글라스 장면과 시선, 현재 몰입 상태(몰입도 · 집중 / 저하 / 이탈, 집중 기준 0.70), 영상 밝기 조절, `초기화`. 글라스를 쓰고 있으면 세션이 저절로 시작되므로 타이머를 누를 일이 없음
- **분석하기** — 세 가지 핵심 기능이 여기에 있음
  - ① **순공시간 자동 측정** — 총 공부 시간과, 그 가운데 집중한 시간(순공시간)
  - ② **집중 · 저하 · 이탈 구간별 학습 통계** — 집중 비율, 최장 집중, 집중 중단 횟수, 저하(기준 미만 60초 이하) · 이탈(60초 넘게) 시간, 몰입도 변화 그래프, 글 읽기(시선이 문제 위에 머문 시간과 벗어난 때)
  - ③ **AI 학습 리포트** — 오늘의 학습 요약 / 집중 패턴 진단 / 다음 학습을 위한 제안. 서버의 Qwen3.5-9B가 위 통계를 읽고 씀(사진 없음), 서버가 없으면 같은 통계로 규칙이 쓴 리포트
- **설정** — 서버 연결 상태(판정 서버 · 언어 모델), 배경 테마, 시선 원 크기, 인식 방식(기본 D-FINE), 분석용 모드(인식한 문제를 영상 위에 표시), 문제 분석 보기(MVP 범위 밖 — 아래), 개발자 모드(FPS · 폰 온도), 서버 키 복사
- **스마트폰 화면 보기** — `smartphone_screen.exe`로 스마트폰 화면을 PC 창에 표시 (통신 확인 · 시연용)

### 몰입도 계산 (앱 안: `core/Features.kt`, `core/Live.kt`, `core/Tracker.kt`)

- 글라스에서 받은 시선 · 눈 깜빡임으로 특징 6개(시선 분산, 시선 고정 평균 길이, 단속 운동 빈도, 깜빡임 빈도, 깜빡임 평균 길이, 눈 감은 비율)를 5초마다 직전 30초 창에서 계산
- 착용자 본인의 창(30초마다 하나씩 쌓임)으로 정규화해 릿지 회귀(`core/ModelData.kt`)에 넣음 — 처음 약 2분(창 4개)이 쌓인 뒤부터 모델 점수가 들어옴
- 서버가 매 장면마다 답한 "시선이 문제 위에 있는가"(D-FINE)로 문제 위 시선 비율을 만들고, 모델 점수와 50:50으로 결합
- 집중 기준 0.70. 기준 미만 구간이 60초 이하면 저하, 넘으면 이탈 (`core/Tracker.kt`)

## 아웃풋

- 측정 결과(학습 통계 · 리포트) → 앱 화면에 표시 (영상 · 시선은 스마트폰에 저장하지 않음)
- 빌드 결과 → `StudyRhythm.apk` · `smartphone_screen.exe` (이 폴더와 저장소 최상위)

## MVP 범위 밖의 코드 (초기 프로토타입)

다음은 이 앱에 남아 있지만 **초기 프로토타입 단계의 코드이며, 최종 MVP 범위에 포함하지 않습니다.**

- **[문제 분석] 탭** — 몰입도가 떨어진 문제의 사진, 저장하기 · 저장한 문제(앱 안의 `files/saved_problems`), AI 분석(문제 유형 분석 · 학습 전략). 코드: `core/Problems.kt`, `core/Coach.kt`의 문제 분석 리포트, `MainActivity.kt`의 문제 분석 페이지. 설정의 **문제 분석 보기**가 기본 켜짐이라 끄지 않으면 캡처와 탭이 동작하고, 끄면 둘 다 사라져 MVP 기능만 남음
- **인식 방식의 ft-SAM · OCR · 규칙기반** — 설정의 선택지로 남아 있음. 기본값과 MVP는 D-FINE
- **문제 사진을 언어 모델에 보내는 입력** — `Writer.kt`의 `pictures`와 `MainActivity.kt`의 사진 판독 질문. 문제 분석에서만 쓰이고, AI 학습 리포트는 사진 없이 통계 문장만 보냄
- **`build.cmd lean`** → `StudyRhythm_lean.apk`: 서버에 연결하지 않고 눈 특징만으로 재는 실험용 빌드 (문제 영역 인식 없음, `core/Edition.kt`)

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `StudyRhythm/` | Android Studio 프로젝트 (Kotlin) |
| `build.cmd` | apk 빌드 (`build.cmd lean`은 위의 실험용 빌드) |
| `build_screen.cmd` · `smartphone_screen.cs` · `smartphone_screen.ico` | 스마트폰 화면 보기 실행파일 빌드 (Windows에 들어 있는 C# 컴파일러 사용) |
| `adb_tcpip.cmd` · `phone_screen.cmd` · `phone.cmd` | adb 열기 · 스마트폰 화면 보기(실행파일이 부르는 스크립트) · 가상 스마트폰에서 실행 |
| `_tools/` | 빌드 도구 · 화면 도구 받기 (`setup.sh`, `fetch.sh`) |
| `tools/` | 몰입도 모델의 계수를 앱(`core/ModelData.kt`)으로 내보내는 개발용 스크립트 — 원본 파이썬 모듈(PC 프로그램)이 있어야 실행되며, 그 모듈은 이 저장소에 없음 |
