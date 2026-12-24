import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from helper.logger import logger

RUNNING_MODE = vision.RunningMode


def _on_result(result, output_image: mp.Image, timestamp_ms: int):
    print(f"Detected {len(result.hand_landmarks)} hand(s) at {timestamp_ms} ms")


def _build(delegate, mode, result_callback) -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/mediapipe/hand_landmarker.task",
            delegate=delegate,
        ),
        running_mode=mode,
        num_hands=2,
        # 只有 LIVE_STREAM 能給 callback，其他模式給了會報錯
        result_callback=result_callback if mode == RUNNING_MODE.LIVE_STREAM else None,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_landmarker(mode=RUNNING_MODE.LIVE_STREAM, result_callback=_on_result) -> vision.HandLandmarker:
    try:
        return _build(python.BaseOptions.Delegate.GPU, mode, result_callback)
    except (RuntimeError, ValueError) as e:
        logger.warning("GPU delegate 初始化失敗，改用 CPU：%s", e)
        return _build(python.BaseOptions.Delegate.CPU, mode, result_callback)


LANDMARKS_DRAWING_SPEC = mp.tasks.vision.drawing_utils.DrawingSpec(
    color=(0, 0, 255),
    thickness=8,
    circle_radius=4
)

CONNECTIONS_DRAWING_SPEC = mp.tasks.vision.drawing_utils.DrawingSpec(
    color=(0, 244, 0),
    thickness=4,
)