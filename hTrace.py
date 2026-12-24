# hTrace - single-file real-time 21-point hand tracking
# Uses MediaPipe's pretrained hand-landmark model for reliable 21-point output.
# No training, no dataset, no project folders.

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from collections import deque
import cv2
import mediapipe as mp

CAMERA_INDEX = 0
WIDTH, HEIGHT = 640, 480
MAX_HANDS = 1
TRAIL_LENGTH = 80

# MediaPipe's 21-landmark hand topology
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (5, 9), (9, 10), (10, 11), (11, 12),  # middle
    (9, 13), (13, 14), (14, 15), (15, 16),# ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17)
]

def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Webcam open nahi ho raha. CAMERA_INDEX ko 1 try karein.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    trails = [deque(maxlen=TRAIL_LENGTH) for _ in range(5)]
    # Landmark IDs for each fingertip: thumb, index, middle, ring, pinky
    tip_ids = [4, 8, 12, 16, 20]

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            model_complexity=0,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65
        ) as hands:

            print("hTrace running. Press Q or ESC to quit; C to clear trails.")

            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame read nahi ho saka.")
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = hands.process(rgb)
                rgb.flags.writeable = True

                if result.multi_hand_landmarks:
                    for hand_no, hand_landmarks in enumerate(result.multi_hand_landmarks):
                        h, w = frame.shape[:2]
                        points = [
                            (int(lm.x * w), int(lm.y * h))
                            for lm in hand_landmarks.landmark
                        ]

                        # Draw complete 21-point skeleton
                        for a, b in CONNECTIONS:
                            cv2.line(frame, points[a], points[b], (70, 220, 120), 2)

                        # Draw joints; fingertip points are highlighted
                        for idx, pt in enumerate(points):
                            color = (0, 165, 255) if idx in tip_ids else (245, 245, 245)
                            radius = 6 if idx in tip_ids else 3
                            cv2.circle(frame, pt, radius, color, -1)
                            cv2.circle(frame, pt, radius + 1, (25, 25, 25), 1)

                        # Keep and draw each fingertip's trajectory
                        for i, landmark_id in enumerate(tip_ids):
                            trails[i].append(points[landmark_id])
                            for j in range(1, len(trails[i])):
                                cv2.line(frame, trails[i][j - 1], trails[i][j],
                                         (255, 150, 40), 2)

                        handedness = "Hand"
                        if result.multi_handedness:
                            handedness = result.multi_handedness[hand_no].classification[0].label

                        cv2.putText(frame, f"{handedness} | 21 landmarks",
                                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65, (70, 220, 120), 2)
                else:
                    for trail in trails:
                        trail.clear()
                    cv2.putText(frame, "Show your hand to the camera",
                                (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, (0, 200, 255), 2)

                cv2.putText(frame, "hTrace | Q: quit | C: clear trails",
                            (12, HEIGHT - 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1)

                cv2.imshow("hTrace - 21 Point Hand Tracking", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    for trail in trails:
                        trail.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
