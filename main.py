import cv2
import time
import mediapipe as mp

from stream import open_camera
from handLandmarker import create_landmarker, LANDMARKS_DRAWING_SPEC, CONNECTIONS_DRAWING_SPEC
from helper.logger import logger
from helper.interval_stats import IntervalStats

KEY_Q = ord("q")

VisionDrawUtils = mp.tasks.vision.drawing_utils
hand_landmarks = []

# 耗時統計：每 0.5 秒結算一次中位數
inference_stats = IntervalStats(500)
capture_stats = IntervalStats(1000)
draw_stats = IntervalStats(1000)
stats_text = ""


def on_detect_landmarks(result, output_image: mp.Image, timestamp_ms: int):
    global hand_landmarks, stats_text
    hand_landmarks = result.hand_landmarks

    # 必須和 main() 產生 timestamp 用同一個時鐘（monotonic）
    now = time.monotonic_ns() // 1_000_000
    spend = now - timestamp_ms

    if r := inference_stats.add(spend):
        stats_text = f"Inference: {r.median_ms:.1f}ms (median), {r.fps:.1f} Detection FPS"
        logger.debug("%s, samples=%d", stats_text, r.count)


def main() -> None:
    with create_landmarker(result_callback=on_detect_landmarks) as landmarker, open_camera(0) as cap:
        while True:
            # 量讀鏡頭時間
            read_cap_start = time.perf_counter()
            ok, frame = cap.read()
            read_cap_spend = (time.perf_counter() - read_cap_start) * 1_000
            if not ok:
                break
            # 水平翻轉
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp = time.monotonic_ns() // 1_000_000
            landmarker.detect_async(mp_image, timestamp)

            # 量繪製時間
            draw_start = time.perf_counter()
            # 繪製每隻手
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
            draw_spend = (time.perf_counter() - draw_start) * 1_000

            if r := capture_stats.add(read_cap_spend):
                logger.info("Capture: %.2fms (median), Loop FPS: %.1f", r.median_ms, r.fps)
            if r := draw_stats.add(draw_spend):
                logger.info("Draw: %.2fms (median)", r.median_ms)
            if cv2.waitKey(1) == KEY_Q:
                break


if __name__ == "__main__":
    main()
