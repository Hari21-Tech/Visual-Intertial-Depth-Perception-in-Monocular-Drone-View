import numpy as np
from config import DEPTH_NEAR_THRESHOLD, FLOW_MAG_THRESHOLD, TTC_THRESHOLD

class FusionEngine:
    def analyze(self, depth, flow_mag, velocity):
        h, w = depth.shape
        third = w // 3

        left_depth = np.mean(depth[:, :third])
        center_depth = np.mean(depth[:, third:2*third])
        right_depth = np.mean(depth[:, 2*third:])



        if flow_mag is not None:
            left_flow = np.mean(flow_mag[:, :third])
            center_flow = np.mean(flow_mag[:, third:2*third])
            right_flow = np.mean(flow_mag[:, 2*third:])
        else:
            left_flow = center_flow = right_flow = 0

        simulated_distance = 1.0 - center_depth + 1e-6
        ttc = simulated_distance / (velocity + 1e-6)

        return {
            "left_depth": left_depth,
            "center_depth": center_depth,
            "right_depth": right_depth,
            "left_flow": left_flow,
            "center_flow": center_flow,
            "right_flow": right_flow,
            "ttc": ttc
        }
