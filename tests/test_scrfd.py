# -*- coding: utf-8 -*-
import insightface
import numpy as np
from typing import Optional, Tuple

class SCRFDDetector:
    def __init__(self, min_confidence=0.5, ctx_id=0):
        self.app = insightface.app.FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=ctx_id)
        self.min_confidence = min_confidence

    def detect(self, image):
        bgr = image[..., ::-1] if image.shape[-1] == 3 else image
        faces = self.app.get(bgr)
        if len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f.det_score)
        if face.det_score < self.min_confidence:
            return None
        x1, y1, x2, y2 = face.bbox.astype(int)
        w, h = x2 - x1, y2 - y1
        landmarks = face.kps.astype(np.float32)
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        x = max(0, x1 - margin_x)
        y = max(0, y1 - margin_y)
        w = min(image.shape[1], x2 + margin_x) - x
        h = min(image.shape[0], y2 + margin_y) - y
        return (x, y, w, h, landmarks)

print("SCRFDDetector defined OK")
