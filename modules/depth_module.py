import torch
import cv2
import numpy as np

class DepthEstimator:
    def __init__(self):
        self.device = torch.device("cpu")

        self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        self.model.to(self.device)
        self.model.eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = midas_transforms.small_transform

    def predict(self, frame):
        frame_small = cv2.resize(frame, (256, 256))
        img = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
               size=(frame.shape[0], frame.shape[1]),
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth = prediction.cpu().numpy()

        # Robust normalization using percentile scaling
        d_min = np.percentile(depth, 5)
        d_max = np.percentile(depth, 95)

        depth = np.clip(depth, d_min, d_max)
        depth = (depth - d_min) / (d_max - d_min + 1e-6)



        return depth
