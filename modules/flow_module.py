import cv2
import numpy as np

class OpticalFlowEstimator:
    def __init__(self):
        self.prev_gray = None

    def compute(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return None, None

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray,
            None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        self.prev_gray = gray

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return flow, magnitude
    
    def draw_flow(self, frame, flow, step=16):
        h, w = frame.shape[:2]
        for y in range(0, h, step):
            for x in range(0, w, step):
                dx, dy = flow[y, x]
                cv2.arrowedLine(
                    frame,
                    (x, y),
                    (int(x + dx), int(y + dy)),
                    (0, 255, 0),
                    1,
                    tipLength=0.3
                )
        return frame

