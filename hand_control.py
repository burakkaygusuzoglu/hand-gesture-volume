import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import time

MODEL_PATH = "hand_landmarker.task"

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode


def get_volume_interface():
    device = AudioUtilities.GetSpeakers()
    volume = device.EndpointVolume.QueryInterface(IAudioEndpointVolume)
    return volume


def count_fingers(hand_landmarks, handedness_name: str) -> int:
    fingers = 0

    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]

    index_tip = hand_landmarks[8]
    index_pip = hand_landmarks[6]

    middle_tip = hand_landmarks[12]
    middle_pip = hand_landmarks[10]

    ring_tip = hand_landmarks[16]
    ring_pip = hand_landmarks[14]

    pinky_tip = hand_landmarks[20]
    pinky_pip = hand_landmarks[18]

    if handedness_name == "Right":
        if thumb_tip.x > thumb_ip.x:
            fingers += 1
    else:
        if thumb_tip.x < thumb_ip.x:
            fingers += 1

    if index_tip.y < index_pip.y:
        fingers += 1
    if middle_tip.y < middle_pip.y:
        fingers += 1
    if ring_tip.y < ring_pip.y:
        fingers += 1
    if pinky_tip.y < pinky_pip.y:
        fingers += 1

    return fingers


def draw_landmarks(frame, hand_landmarks):
    h, w, _ = frame.shape
    for lm in hand_landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)


def get_gesture_label(finger_count: int) -> str:
    if finger_count == 0:
        return "FIST / MUTE"
    elif finger_count == 1:
        return "ONE / IDLE"
    elif finger_count == 2:
        return "TWO / VOLUME UP"
    elif finger_count == 3:
        return "THREE / VOLUME DOWN"
    elif finger_count == 4:
        return "FOUR / IDLE"
    elif finger_count == 5:
        return "OPEN PALM / UNMUTE"
    return "UNKNOWN"


def apply_volume_command(volume, finger_count: int) -> str:
    current = volume.GetMasterVolumeLevelScalar()

    if finger_count == 2:
        new_volume = min(current + 0.03, 1.0)
        volume.SetMasterVolumeLevelScalar(new_volume, None)
        return "Volume Up"

    elif finger_count == 3:
        new_volume = max(current - 0.03, 0.0)
        volume.SetMasterVolumeLevelScalar(new_volume, None)
        return "Volume Down"

    elif finger_count == 0:
        volume.SetMute(1, None)
        return "Muted"

    elif finger_count == 5:
        volume.SetMute(0, None)
        return "Unmuted"

    return "Idle"


def main():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera could not be opened.")
        return

    volume = get_volume_interface()

    timestamp_ms = 0
    last_action_time = 0
    action_delay = 0.35
    last_action_text = "Idle"

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame could not be read.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms += 33
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks and result.handedness:
                hand_landmarks = result.hand_landmarks[0]
                handedness_name = result.handedness[0][0].category_name

                draw_landmarks(frame, hand_landmarks)

                finger_count = count_fingers(hand_landmarks, handedness_name)
                gesture_label = get_gesture_label(finger_count)

                current_time = time.time()
                if current_time - last_action_time > action_delay:
                    last_action_text = apply_volume_command(volume, finger_count)
                    last_action_time = current_time

                h, w, _ = frame.shape
                xs = [lm.x for lm in hand_landmarks]
                ys = [lm.y for lm in hand_landmarks]

                x_min = int(min(xs) * w)
                y_min = int(min(ys) * h) - 20
                y_min = max(y_min, 50)

                cv2.putText(
                    frame,
                    f"{handedness_name} Hand",
                    (x_min, y_min - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Fingers: {finger_count}",
                    (x_min, y_min),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Gesture: {gesture_label}",
                    (x_min, y_min + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 200, 255),
                    2
                )

            volume_percent = int(volume.GetMasterVolumeLevelScalar() * 100)
            is_muted = volume.GetMute()

            cv2.putText(
                frame,
                f"System Volume: {volume_percent}%",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Mute: {'ON' if is_muted else 'OFF'}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Action: {last_action_text}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.imshow("Hand Gesture Volume Control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()