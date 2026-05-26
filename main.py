import time
import cv2 as cv
import mediapipe as mp
import numpy as np
import os
import json
import random
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


DATASET_DIR = "dataset/user"
PROFILE_PATH = os.path.join(DATASET_DIR, "profile.json")
MODEL_PATH = "models/face_landmarker.task"
RECORD_PATH = os.path.join(DATASET_DIR, "record.json")

def ensure_dataset_dir():
    os.makedirs(DATASET_DIR, exist_ok=True)
def load_record():
    ensure_dataset_dir()

    if not os.path.exists(RECORD_PATH):
        return {
            "total_games": 0,
            "wins": 0,
            "losses": 0,
            "history": []
        }

    with open(RECORD_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_record(record):
    ensure_dataset_dir()

    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4, ensure_ascii=False)


def add_game_record(final_result, player_score, computer_score):
    """
    게임 결과를 record.json에 누적 저장한다.
    final_result: "WIN" 또는 "LOSE"
    """

    if final_result not in ["WIN", "LOSE"]:
        print("정상적으로 끝난 게임이 아니므로 기록하지 않습니다.")
        return

    record = load_record()

    record["total_games"] += 1

    if final_result == "WIN":
        record["wins"] += 1
    else:
        record["losses"] += 1

    record["history"].append({
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "result": final_result,
        "score": f"{player_score}-{computer_score}"
    })

    save_record(record)

    print()
    print("===== 누적 전적 =====")
    print(f"총 게임 수: {record['total_games']}")
    print(f"승리: {record['wins']}")
    print(f"패배: {record['losses']}")

    win_rate = record["wins"] / record["total_games"] * 100
    print(f"승률: {win_rate:.1f}%")

def save_profile(front_feature, left_feature=None, right_feature=None):
    ensure_dataset_dir()

    profile = {
        "name": "user",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "front_feature": front_feature.tolist(),
        "left_feature": left_feature.tolist() if left_feature is not None else None,
        "right_feature": right_feature.tolist() if right_feature is not None else None
    }

    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=4, ensure_ascii=False)

    print(f"profile.json 저장 완료: {PROFILE_PATH}")


def load_profile():
    if not os.path.exists(PROFILE_PATH):
        return None

    with open(PROFILE_PATH, "r", encoding="utf-8") as f:
        profile = json.load(f)

    return profile

def register_user():
    print()
    print("===== 신규 얼굴 등록을 시작합니다 =====")

    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return False

    try:
        landmarker = create_face_landmarker()
    except Exception as e:
        print("FaceLandmarker 생성 실패")
        print(e)
        cap.release()
        return False

    print()
    print("[1/3] 정면을 5초간 바라봐주세요.")
    front_feature = capture_face_samples_with_camera(cap, landmarker, "front", seconds=5)

    if front_feature is None:
        print("정면 얼굴 등록 실패")
        landmarker.close()
        cap.release()
        cv.destroyAllWindows()
        return False

    print()
    print("[2/3] 왼쪽을 5초간 바라봐주세요.")
    left_feature = capture_face_samples_with_camera(cap, landmarker, "left", seconds=5)

    if left_feature is None:
        print("왼쪽 얼굴 등록 실패")
        landmarker.close()
        cap.release()
        cv.destroyAllWindows()
        return False

    print()
    print("[3/3] 오른쪽을 5초간 바라봐주세요.")
    right_feature = capture_face_samples_with_camera(cap, landmarker, "right", seconds=5)

    if right_feature is None:
        print("오른쪽 얼굴 등록 실패")
        landmarker.close()
        cap.release()
        cv.destroyAllWindows()
        return False

    landmarker.close()
    cap.release()
    cv.destroyAllWindows()

    save_profile(front_feature, left_feature, right_feature)

    print("신규 얼굴 등록 완료!")
    return True

def compare_features(feature1, feature2):
    f1 = np.array(feature1, dtype=np.float32)
    f2 = np.array(feature2, dtype=np.float32)

    return np.linalg.norm(f1 - f2)


def verify_user(current_feature, saved_feature):
    distance = compare_features(current_feature, saved_feature)

    print(f"distance: {distance:.4f}")

    threshold = 0.15

    if distance < threshold:
        return True, distance
    else:
        return False, distance
# MediaPipe Face Landmarker의 landmark index
LANDMARKS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "left_mouth": 61,
    "right_mouth": 291,
}
def get_point(face_landmarks, name, frame_shape):
    h, w, _ = frame_shape
    idx = LANDMARKS[name]
    lm = face_landmarks[idx]
    return int(lm.x * w), int(lm.y * h)

def get_left_right_direction(face_landmarks, frame_shape):
    """
    얼굴 landmark를 이용해서 좌/우 방향만 판정한다.
    코끝이 얼굴 중심에서 얼마나 벗어났는지를 사용한다.
    """

    nose_x, nose_y = get_point(face_landmarks, "nose_tip", frame_shape)

    le_x, le_y = get_point(face_landmarks, "left_eye_outer", frame_shape)
    re_x, re_y = get_point(face_landmarks, "right_eye_outer", frame_shape)
    lm_x, lm_y = get_point(face_landmarks, "left_mouth", frame_shape)
    rm_x, rm_y = get_point(face_landmarks, "right_mouth", frame_shape)

    # 얼굴 중심 x좌표
    face_center_x = (le_x + re_x + lm_x + rm_x) / 4

    # 얼굴 크기 기준값. 눈 사이 거리 사용
    face_width = abs(re_x - le_x)

    if face_width < 1:
        return "UNKNOWN", 0.0

    # 코가 얼굴 중심에서 얼마나 벗어났는지 정규화
    nose_offset = (nose_x - face_center_x) / face_width

    # threshold는 테스트하면서 조절
    threshold = 0.08

    if nose_offset < -threshold:
        direction = "LEFT"
    elif nose_offset > threshold:
        direction = "RIGHT"
    else:
        direction = "FRONT"

    return direction, nose_offset
def start_game():
    """
    5판 3선승제 참참참 게임.
    먼저 3승을 하면 사용자 승리,
    먼저 3패를 하면 사용자 패배.
    """

    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return None

    try:
        landmarker = create_face_landmarker()
    except Exception as e:
        print("FaceLandmarker 생성 실패")
        print(e)
        cap.release()
        return None

    player_score = 0
    computer_score = 0
    round_num = 1

    print()
    print("===== 참참참 게임 시작 =====")
    print("규칙: 컴퓨터가 가리킨 방향과 같은 방향을 보면 패배입니다.")
    print("먼저 3승을 하면 승리합니다.")
    print("ESC를 누르면 종료합니다.")

    while round_num <= 5 and player_score < 3 and computer_score < 3:
        result = play_one_round(
            landmarker,
            cap,
            round_num,
            player_score,
            computer_score
        )

        if result is None:
            landmarker.close()
            cap.release()
            cv.destroyAllWindows()
            return None

        if result == "WIN":
            player_score += 1
            print(f"{round_num}라운드: 승리")
        elif result == "LOSE":
            computer_score += 1
            print(f"{round_num}라운드: 패배")
        else:
            print(f"{round_num}라운드: 무효 / 다시 진행")

        # DRAW이면 라운드 번호를 올리지 않고 다시 진행해도 됨
        if result != "DRAW":
            round_num += 1

        # 결과 잠깐 보여주기
        show_round_result(result, player_score, computer_score)

    if player_score >= 3:
        final_result = "WIN"
        print("최종 결과: 승리!")
    else:
        final_result = "LOSE"
        print("최종 결과: 패배!")

    landmarker.close()
    cap.release()
    cv.destroyAllWindows()

    return final_result, player_score, computer_score
def show_round_result(result, player_score, computer_score):
    """
    라운드 결과를 1초 정도 보여주는 간단한 화면.
    """

    result_img = np.zeros((400, 700, 3), dtype=np.uint8)

    if result == "WIN":
        text = "ROUND WIN!"
    elif result == "LOSE":
        text = "ROUND LOSE!"
    else:
        text = "DRAW - TRY AGAIN"

    cv.putText(
        result_img,
        text,
        (80, 150),
        cv.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255, 255, 255),
        3,
        cv.LINE_AA,
    )

    cv.putText(
        result_img,
        f"Score  You {player_score} : {computer_score} CPU",
        (100, 230),
        cv.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 0),
        2,
        cv.LINE_AA,
    )

    cv.imshow("Face ChamChamCham Game", result_img)
    cv.waitKey(1000)
def play_one_round(landmarker, cap, round_num, player_score, computer_score):
    """
    참참참 한 라운드를 진행한다.
    컴퓨터가 LEFT/RIGHT 중 하나를 고르고,
    사용자의 얼굴 방향이 같으면 패배, 다르면 승리.
    """

    computer_direction = random.choice(["LEFT", "RIGHT"])

    phase = "ready"
    phase_start = time.time()

    user_direction = "FRONT"
    nose_offset = 0.0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("프레임을 읽을 수 없습니다.")
            return None

        frame = cv.flip(frame, 1)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]
            draw_selected_landmarks(frame, face_landmarks)

            user_direction, nose_offset = get_left_right_direction(
                face_landmarks,
                frame.shape
            )
        else:
            user_direction = "NO_FACE"

        elapsed = time.time() - phase_start

        # -----------------------------
        # 화면 기본 정보 출력
        # -----------------------------
        cv.putText(
            frame,
            f"Round {round_num} / 5",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Score  You {player_score} : {computer_score} CPU",
            (20, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Your direction: {user_direction}",
            (20, 120),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Nose offset: {nose_offset:.3f}",
            (20, 155),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv.LINE_AA,
        )

        # -----------------------------
        # ready 단계
        # -----------------------------
        if phase == "ready":
            remaining = max(0, 5.0 - elapsed)

            cv.putText(
                frame,
                "Ready...",
                (20, 220),
                cv.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
                cv.LINE_AA,
            )

            cv.putText(
                frame,
                f"{remaining:.1f}",
                (20, 270),
                cv.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
                cv.LINE_AA,
            )

            if elapsed >= 5.0:
                phase = "cham"
                phase_start = time.time()

        # -----------------------------
        # 참참참 방향 공개 단계
        # -----------------------------
        elif phase == "cham":
            cv.putText(
                frame,
                f"CHAM CHAM CHAM!",
                (20, 220),
                cv.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3,
                cv.LINE_AA,
            )

            cv.putText(
                frame,
                f"CPU points: {computer_direction}",
                (20, 280),
                cv.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3,
                cv.LINE_AA,
            )

            # 방향 공개 후 1.0초 뒤 현재 방향으로 판정
            if elapsed >= 1.0:
                if user_direction == "NO_FACE" or user_direction == "FRONT":
                    round_result = "DRAW"
                elif user_direction == computer_direction:
                    round_result = "LOSE"
                else:
                    round_result = "WIN"

                return round_result

        cv.imshow("Face ChamChamCham Game", frame)

        key = cv.waitKey(1) & 0xFF
        if key == 27:
            print("게임을 종료했습니다.")
            return None
def draw_selected_landmarks(frame, face_landmarks):
    """
    검출된 얼굴 landmark 중 필요한 점만 화면에 표시한다.
    """
    h, w, _ = frame.shape

    for name, idx in LANDMARKS.items():
        landmark = face_landmarks[idx]

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        cv.circle(frame, (x, y), 5, (0, 255, 0), -1)
        cv.putText(
            frame,
            name,
            (x + 5, y - 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv.LINE_AA,
        )
def capture_face_samples_with_camera(cap, landmarker, direction_name="front", seconds=3):
    """
    전달받은 카메라와 landmarker를 사용하여 지정한 시간 동안 얼굴 landmark를 수집하고,
    feature들의 평균값을 반환한다.
    """
    features = []
    start_time = time.time()

    print(f"{direction_name} 얼굴 수집 시작")
    print(f"{seconds}초 동안 카메라를 바라봐주세요.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("프레임을 읽을 수 없습니다.")
            break

        frame = cv.flip(frame, 1)

        elapsed = time.time() - start_time
        remaining = max(0, seconds - elapsed)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]

            draw_selected_landmarks(frame, face_landmarks)

            feature = extract_face_feature(face_landmarks, frame.shape)

            if feature is not None:
                features.append(feature)

            cv.putText(
                frame,
                "Face detected",
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv.LINE_AA,
            )
        else:
            cv.putText(
                frame,
                "No face",
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv.LINE_AA,
            )

        cv.putText(
            frame,
            f"Look {direction_name.upper()}",
            (20, 90),
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Time: {remaining:.1f}",
            (20, 140),
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Samples: {len(features)}",
            (20, 190),
            cv.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 0),
            2,
            cv.LINE_AA,
        )

        cv.imshow("Face Capture", frame)

        key = cv.waitKey(1) & 0xFF
        if key == 27:
            print("수집을 취소했습니다.")
            return None

        if elapsed >= seconds:
            break

    if len(features) == 0:
        print("수집된 얼굴 feature가 없습니다.")
        return None

    avg_feature = np.mean(features, axis=0)

    print(f"수집된 feature 개수: {len(features)}")
    print("평균 feature:")
    print(avg_feature)

    return avg_feature


def capture_face_samples(direction_name="front", seconds=3):
    """
    지정한 시간 동안 얼굴 landmark를 수집하고,
    feature들의 평균값을 반환한다.
    """
    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return None

    try:
        landmarker = create_face_landmarker()
    except Exception as e:
        print("FaceLandmarker 생성 실패")
        print(e)
        cap.release()
        return None

    features = []
    start_time = time.time()

    print(f"{direction_name} 얼굴 수집 시작")
    print(f"{seconds}초 동안 카메라를 바라봐주세요.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("프레임을 읽을 수 없습니다.")
            break

        frame = cv.flip(frame, 1)

        elapsed = time.time() - start_time
        remaining = max(0, seconds - elapsed)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        timestamp_ms = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]

            draw_selected_landmarks(frame, face_landmarks)

            feature = extract_face_feature(face_landmarks, frame.shape)

            if feature is not None:
                features.append(feature)

            cv.putText(
                frame,
                "Face detected",
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv.LINE_AA,
            )
        else:
            cv.putText(
                frame,
                "No face",
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv.LINE_AA,
            )

        cv.putText(
            frame,
            f"Look {direction_name.upper()}",
            (20, 90),
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Time: {remaining:.1f}",
            (20, 140),
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv.LINE_AA,
        )

        cv.putText(
            frame,
            f"Samples: {len(features)}",
            (20, 190),
            cv.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 0),
            2,
            cv.LINE_AA,
        )

        cv.imshow("Face Capture", frame)

        key = cv.waitKey(1) & 0xFF
        if key == 27:
            print("수집을 취소했습니다.")
            landmarker.close()
            cap.release()
            cv.destroyAllWindows()
            return None

        if elapsed >= seconds:
            break

    landmarker.close()
    cap.release()
    cv.destroyAllWindows()

    if len(features) == 0:
        print("수집된 얼굴 feature가 없습니다.")
        return None

    avg_feature = np.mean(features, axis=0)

    print(f"수집된 feature 개수: {len(features)}")
    print("평균 feature:")
    print(avg_feature)

    return avg_feature
def extract_face_feature(face_landmarks, frame_shape):
    """
    얼굴 landmark를 사용자 비교용 feature vector로 변환한다.

    기준:
    - 양쪽 눈 바깥점을 기준으로 얼굴 크기를 정규화
    - 코, 턱, 입꼬리 등의 상대 위치를 feature로 사용
    """
    h, w, _ = frame_shape

    def lm_point(name):
        idx = LANDMARKS[name]
        lm = face_landmarks[idx]
        return np.array([lm.x * w, lm.y * h], dtype=np.float32)

    nose = lm_point("nose_tip")
    chin = lm_point("chin")
    left_eye = lm_point("left_eye_outer")
    right_eye = lm_point("right_eye_outer")
    left_mouth = lm_point("left_mouth")
    right_mouth = lm_point("right_mouth")

    # 기준점: 양쪽 눈의 중간
    eye_center = (left_eye + right_eye) / 2.0

    # 얼굴 크기 기준: 양쪽 눈 사이 거리
    eye_dist = np.linalg.norm(right_eye - left_eye)

    if eye_dist < 1e-6:
        return None

    # 각 점을 눈 중심 기준 상대 좌표로 바꾸고, 눈 사이 거리로 정규화
    points = [
        nose,
        chin,
        left_eye,
        right_eye,
        left_mouth,
        right_mouth,
    ]

    feature = []

    for p in points:
        normalized = (p - eye_center) / eye_dist
        feature.extend(normalized.tolist())

    return np.array(feature, dtype=np.float32)
def create_face_landmarker():
    """
    최신 MediaPipe Tasks API 방식으로 FaceLandmarker 생성.
    """
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.FaceLandmarker.create_from_options(options)
def main():
    print("===== Face ChamChamCham =====")
    print("정면을 3초간 바라봐주세요.")

    current_front_feature = capture_face_samples("front", seconds=3)

    if current_front_feature is None:
        print("얼굴 인식 실패")
        return

    profile = load_profile()

    if profile is None:
        print()
        print("등록된 얼굴 정보가 없습니다.")
        print("신규 등록을 진행합니다.")

        success = register_user()

        if success:
            print("등록 완료. 게임을 시작하려면 다시 실행해주세요.")
        else:
            print("등록 실패")
        return

    saved_front_feature = profile["front_feature"]

    success, distance = verify_user(current_front_feature, saved_front_feature)

    if success:
        print()
        print("인증 성공!")
        print("등록된 사용자입니다.")
        final_result = start_game()
        
        if final_result is not None:
            final_result_str, player_score, computer_score = final_result
            print("게임 결과:", final_result_str)
            add_game_record(final_result_str, player_score, computer_score)
    else:
        print()
        print("등록된 사용자와 다릅니다.")
        print("신규 등록을 진행합니다.")

        success = register_user()

        if success:
            print("등록 완료. 게임을 시작하려면 다시 실행해주세요.")
        else:
            print("등록 실패")

if __name__ == "__main__":
    
    main()