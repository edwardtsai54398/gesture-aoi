import cv2
import time
import statistics
import mediapipe as mp

from stream import open_camera
from handLandmarker import create_landmarker, LANDMARKS_DRAWING_SPEC, CONNECTIONS_DRAWING_SPEC
from helper.logger import logger

KEY_Q = ord("q")

VisionDrawUtils = mp.tasks.vision.drawing_utils
hand_landmarks = []

# 推論耗時統計：收集兩次更新之間的 spend，每 STATS_INTERVAL_MS 算一次中位數
STATS_INTERVAL_MS = 500
_spends: list[int] = []
_last_stats_ms: int | None = None  # 上次更新統計的時間，第一次 callback 才初始化
stats_text = ""


def on_detect_landmarks(result, output_image: mp.Image, timestamp_ms: int):
    global hand_landmarks, _spends, _last_stats_ms, stats_text
    hand_landmarks = result.hand_landmarks

    # 必須和 main() 產生 timestamp 用同一個時鐘（monotonic）
    now = time.monotonic_ns() // 1_000_000
    spend = now - timestamp_ms

    if _last_stats_ms is None:
        # 第一次 callback 只當作計時起點，避免從 0 起算讓第一次 FPS 失真
        _last_stats_ms = now
        return

    _spends.append(spend)
    elapsed = now - _last_stats_ms
    if elapsed < STATS_INTERVAL_MS:
        return
    samples, _spends = _spends, []
    _last_stats_ms = now

    median = statistics.median(samples)
    fps = len(samples) * 1_000 / elapsed  # 實際 FPS：這段時間內收到幾次推論結果
    stats_text = f"Inference: {median:.1f}ms (median), {fps:.1f} Detection FPS"
    logger.debug("%s, samples=%d", stats_text, len(samples))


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
            if stats_text:
                cv2.putText(frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2)
            cv2.imshow("video", frame)
            if cv2.waitKey(1) == KEY_Q:
                break


if __name__ == "__main__":
    main()
