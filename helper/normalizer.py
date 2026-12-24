

def normalize_landmarks(landmarks):
  flat = [coord for p in landmarks for coord in (p.x, p.y, p.z)]
  max_v = max(map(lambda v: abs(v),flat))
  return [v / max_v for v in flat]