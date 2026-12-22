import cv2
import time
import mediapipe as mp

from stream import open_camera
from handLandmarker import create_landmarker, LANDMARKS_DRAWING_SPEC, CONNECTIONS_DRAWING_SPEC

KEY_Q = ord("q")

VisionDrawUtils = mp.tasks.vision.drawing_utils
hand_landmarks = []

def on_detect_landmarks(result, output_image: mp.Image, timestamp_ms: int):
    global hand_landmarks
    hand_landmarks = result.hand_landmarks

def main() -> None:
    with create_landmarker(on_detect_landmarks) as landmarker, open_camera(0) as cap:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp = time.monotonic_ns() // 1_000_000
            landmarker.detect_async(mp_image, timestamp)

            for landmarks in hand_landmarks:
                VisionDrawUtils.draw_landmarks(
                    image=frame, 
                    landmark_list=landmarks,
                    connections=mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    landmark_drawing_spec=LANDMARKS_DRAWING_SPEC,
                    connection_drawing_spec=CONNECTIONS_DRAWING_SPEC,
                    )
            cv2.imshow("video", frame)
            if cv2.waitKey(1) == KEY_Q:
                break


if __name__ == "__main__":
    main()
