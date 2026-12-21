from collections.abc import Generator
from contextlib import contextmanager

import cv2


def get_camera(index: int = 0) -> cv2.VideoCapture:
    """開啟攝影機並回傳 VideoCapture，開不起來就丟錯。"""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("Camera cannot be opened")
    print("Camera is opened!!")
    return cap


def close_camera(cap: cv2.VideoCapture) -> None:
    """釋放攝影機並關閉所有 OpenCV 視窗。"""
    cap.release()
    cv2.destroyAllWindows()
    print("Camera is closed.")


@contextmanager
def open_camera(index: int = 0) -> Generator[cv2.VideoCapture, None, None]:
    """以 with 使用相機，離開區塊時（包含發生例外）一定會關閉。

    用法：
        with open_camera(0) as cap:
            ...
    """
    cap = get_camera(index)
    try:
        yield cap
    finally:
        close_camera(cap)
