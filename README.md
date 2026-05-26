# faceCHAM 

얼굴 방향 인식으로 플레이하는 **참참참 게임**

얼굴을 정면, 좌측, 우측으로 움직여서 컴퓨터와 대결하는 게임입니다. MediaPipe의 얼굴 인식 기술을 활용하여 실시간으로 얼굴 방향을 감지하고 게임 결과를 판정합니다.

##  특징

- **얼굴 인증 시스템**: 정면/좌측/우측 3방향 얼굴 데이터로 사용자 신원 확인
- **실시간 얼굴 감지**: MediaPipe FaceLandmarker를 이용한 고정밀 얼굴 landmark 추출
- **게임 기록 저장**: 모든 게임 결과를 JSON으로 누적 저장
- **직관적인 GUI**: OpenCV 기반 실시간 카메라 피드와 게임 인터페이스

## 게임 규칙

**"참참참" 게임 (5판 3선승제)**

1. 게임 시작 후 5초간 준비
2. "CHAM CHAM CHAM!" 음성과 함께 컴퓨터가 LEFT 또는 RIGHT 방향 선택
3. 사용자의 현재 얼굴 방향으로 판정 (선택 공개 후 1.0초):
   - **같은 방향** → 패배 (LOSE)
   - **다른 방향** → 승리 (WIN)
   - **정면 또는 얼굴 미인식** → 무승부 (DRAW) - 라운드 재진행

**먼저 3승을 하면 게임 승리!**

## 기술 스택

- **Python 3.x**
- **MediaPipe Tasks**: 얼굴 landmark 감지
- **OpenCV (cv2)**: 카메라 입력 및 영상 처리
- **NumPy**: 수치 계산 및 특징 벡터 처리

##  시스템 요구사항

- Python 3.8 이상
- 웹캠 (내장 또는 USB 카메라)
- 충분한 조명 환경

## 설치 및 실행

### 1단계: 저장소 클론
```bash
git clone <repository-url>
cd faceCHAM
```

### 2단계: 요구사항 설치
```bash
pip install -r requirements.txt
```

### 3단계: 모델 파일 준비
MediaPipe Face Landmarker 모델이 필요합니다.
```bash
mkdir -p models
# models/face_landmarker.task 파일 준비
```

(MediaPipe 공식 모델 다운로드: https://developers.google.com/mediapipe/solutions/vision/face_landmarker)

### 4단계: 프로그램 실행
```bash
python main.py
```

##  스크린샷

아래는 실행 중인 `faceCHAM` 화면 예시입니다. `terminal.png` 파일을 `README.md`와 같은 위치에 두면 자동으로 표시됩니다.

![faceCHAM 실행 화면](test.png)
![terminal](terminal.png)
##  파일 구조

```
faceCHAM/
├── main.py                    # 메인 프로그램
├── requirements.txt           # 요구사항 패키지 목록
├── README.md                  # 프로젝트 설명 (본 파일)
├── LICENSE                    # 라이선스
├── models/
│   └── face_landmarker.task   # MediaPipe 얼굴 인식 모델
└── dataset/
    └── user/
        ├── profile.json       # 등록된 사용자 얼굴 특징
        └── record.json        # 게임 전적 기록
```

##  프로그램 흐름

```
시작
  ↓
[얼굴 인증]
  ├─ 현재 정면 얼굴 촬영 (3초)
  ├─ 저장된 프로필과 비교
  └─ 인증 성공/실패 판정
  ↓
인증 실패 → [신규 등록]
           ├─ 정면 촬영 (5초)
           ├─ 좌측 촬영 (5초)
           ├─ 우측 촬영 (5초)
           └─ 프로필 저장
  ↓
[게임 진행]
  ├─ 5라운드 또는 한쪽이 3승할 때까지 진행
  ├─ 각 라운드마다 승리/패배 판정
  └─ 게임 결과 저장
  ↓
종료

```

##  얼굴 인식 알고리즘

### 사용자 인증
- MediaPipe에서 468개의 얼굴 landmark 추출
- 양쪽 눈 바깥점을 기준으로 얼굴 크기 정규화
- 코, 턱, 입꼬리 등 6개 주요 점의 상대 위치를 특징 벡터로 변환
- 유클리드 거리 계산으로 등록된 얼굴과 비교 (threshold: 0.15)

### 얼굴 방향 인식
- 코의 X좌표가 얼굴 중심에서 벗어난 정도로 LEFT/RIGHT/FRONT 판정
- 눈 사이 거리로 정규화하여 거리 불변성 확보
- threshold: ±0.08

## 🎮 게임 플레이 예시

1. 프로그램 시작 후 정면을 바라봐 사용자 인증
2. 인증 성공하면 게임 시작
3. "Ready..." 카운트다운 (5초)
4. "CHAM CHAM CHAM!" 나타나면서 컴퓨터 선택 공개
5. 선택 공개 후 1.0초 동안 당신의 얼굴 방향으로 승패 결정
6. 라운드 결과 표시 (1초)
7. 반복...
8. 3승 또는 3패 달성 시 게임 종료, 전적 저장

**게임 중 ESC 키로 언제든지 종료 가능**

## 📊 게임 기록

게임 결과는 `dataset/user/record.json`에 자동 저장됩니다.

```json
{
    "total_games": 5,
    "wins": 3,
    "losses": 2,
    "history": [
        {
            "date": "2026-05-26 14:30:45",
            "result": "WIN",
            "score": "3-2"
        },
        ...
    ]
}
```

##  주요 함수

| 함수명 | 설명 |
|--------|------|
| `register_user()` | 신규 사용자 얼굴 등록 |
| `verify_user()` | 현재 얼굴과 저장된 프로필 비교 |
| `start_game()` | 게임 진행 시작 |
| `play_one_round()` | 한 라운드 게임 진행 |
| `get_left_right_direction()` | 얼굴 방향 인식 |
| `extract_face_feature()` | 얼굴을 특징 벡터로 변환 |

##  키보드 컨트롤

- **ESC**: 현재 진행 중인 작업 취소 또는 게임 종료

## 트러블슈팅

### "카메라를 열 수 없습니다" 오류
- 다른 프로그램에서 카메라를 사용 중인지 확인
- 카메라 권한 확인 (Windows/Mac/Linux)
- 카메라 드라이버 업데이트

### "얼굴 인식 실패" 오류
- 충분한 조명이 있는지 확인
- 얼굴이 카메라에 명확하게 보이는지 확인
- 카메라 각도 조정
- 얼굴이 너무 작거나 너무 크지 않은지 확인

### 게임이 자꾸 DRAW가 되는 경우
- 얼굴 방향을 더 명확하게 움직여주세요
- 얼굴이 정면, 좌측, 우측 중 하나로 명확하게 보여야 합니다

##  라이선스

MIT License - 자유롭게 사용, 수정, 배포 가능합니다.

##  개발자

faceCHAM 프로젝트
22101175 박상언
---

**버전**: 1.0  
**마지막 업데이트**: 2026-05-26
