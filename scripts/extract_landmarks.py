import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import json
from pathlib import Path, PurePath
import mediapipe as mp

from handLandmarker import create_landmarker, RUNNING_MODE
from helper.logger import logger
from helper.normalizer import normalize_landmarks

SAMPLE_PATH = Path("samples/gesture-video")
OUTPUT_PATH = Path("samples/gesture-landmarks")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


for split_dir in SAMPLE_PATH.iterdir():
  if not split_dir.is_dir(): continue
  samples = []
  split = PurePath(split_dir).name

  for category_dir in split_dir.iterdir():
    if not category_dir.is_dir(): continue
    category = PurePath(category_dir).name

    for file_path in category_dir.iterdir():
      if not file_path.is_file() or file_path.suffix.lower() not in VIDEO_EXTS: continue
      # 一支影片一個 landmarker，因為 timestamp 要漸增，每支影片會從 0 開始
      with create_landmarker(mode=RUNNING_MODE.VIDEO) as landmarker:
        filename = file_path.name
        cap = cv2.VideoCapture(str(file_path))
        try:
          fps = cap.get(cv2.CAP_PROP_FPS)
          frame_index = 0
          legal_frames = []

          if not cap.isOpened():
              raise RuntimeError(f"無法取得影片來源: {file_path}")
          while cap.isOpened():
              ok, frame = cap.read()
              if not ok: break

              rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
              mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
              timestamp_ms = round((frame_index * 1000) / fps)

              result = landmarker.detect_for_video(mp_image, timestamp_ms)

              if len(result.hand_world_landmarks):
                  landmarks = result.hand_world_landmarks[0]
                  sample = {
                        "frame_index": frame_index,
                        "video_filename": filename,
                        "category_name": category,
                        "split": split,
                        "landmarks": normalize_landmarks(landmarks)
                  }
                  legal_frames.append(sample)
              frame_index += 1

          # 計算一支影片有效幀的比例
          legal_ratio = len(legal_frames) / (frame_index)
          logger.info("影片：[%s] 有效幀比例: %s", file_path, f"{len(legal_frames)} / {(frame_index + 1)}")
          if legal_ratio < 0.5:
             logger.warning("影片 [%s] 有效幀比例過低", file_path)
          samples.extend(legal_frames)
        finally:
          cap.release()

    (OUTPUT_PATH / split).mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH / split / "data.json", "w") as f:
      json.dump(samples, f)

