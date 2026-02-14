import cv2
import time
import numpy as np

from modules.depth_module import DepthEstimator
from modules.flow_module import OpticalFlowEstimator
from modules.imu_module import IMUSimulator
from modules.fusion_module import FusionEngine
from modules.decision_module import DecisionEngine

from config import FRAME_WIDTH, FRAME_HEIGHT



depth_estimator = DepthEstimator()
flow_estimator = OpticalFlowEstimator()
imu = IMUSimulator()
fusion = FusionEngine()
decision_engine = DecisionEngine()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

prev_time = time.time()
frame_count = 0
depth = None

blink_state = False
blink_timer = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % 3 == 0:
        depth = depth_estimator.predict(frame)

    if depth is None:
        continue


    flow, flow_mag = flow_estimator.compute(frame)

    velocity = imu.get_velocity()

    metrics = fusion.analyze(depth, flow_mag, velocity)
    decision = decision_engine.decide(metrics)


    depth_colored = (depth * 255).astype("uint8")
    depth_colored = cv2.applyColorMap(depth_colored, cv2.COLORMAP_MAGMA)

    h, w = frame.shape[:2]
    third = w // 3

    overlay = frame.copy()


    danger_color = (0, 0, 255)

    if metrics["center_depth"] > 0.6:
        cv2.rectangle(overlay, (third, 0), (2 * third, h), danger_color, -1)

    if metrics["left_depth"] > 0.6:
        cv2.rectangle(overlay, (0, 0), (third, h), danger_color, -1)

    if metrics["right_depth"] > 0.6:
        cv2.rectangle(overlay, (2 * third, 0), (w, h), danger_color, -1)


    alpha = 0.2
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


    cv2.line(frame, (third, 0), (third, h), (255, 255, 0), 2)
    cv2.line(frame, (2 * third, 0), (2 * third, h), (255, 255, 0), 2)


    if flow is not None:
        frame = flow_estimator.draw_flow(frame, flow)


    center_x = w // 2
    center_y = h // 2


    cv2.line(frame, (center_x - 20, center_y),
             (center_x + 20, center_y), (0, 255, 0), 2)
    cv2.line(frame, (center_x, center_y - 20),
             (center_x, center_y + 20), (0, 255, 0), 2)


    cv2.line(frame, (10, 10), (60, 10), (0, 255, 0), 2)
    cv2.line(frame, (10, 10), (10, 60), (0, 255, 0), 2)

    cv2.line(frame, (w - 10, 10), (w - 60, 10), (0, 255, 0), 2)
    cv2.line(frame, (w - 10, 10), (w - 10, 60), (0, 255, 0), 2)


    cv2.line(frame, (0, center_y), (w, center_y), (0, 100, 0), 1)


    current_time = time.time()
    fps = 1 / (current_time - prev_time + 1e-6)
    prev_time = current_time


    
    color = (0, 255, 255)

    if decision == "GO LEFT":
        color = (255, 0, 0)

    elif decision == "GO RIGHT":
        color = (0, 255, 0)

    elif decision in ["STOP", "EMERGENCY STOP"]:
        color = (0, 0, 255)

    cv2.putText(frame, f"{decision}",
                (w//2 - 150, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                color,
                4)


    cv2.putText(frame, f"TTC: {metrics['ttc']:.2f}s", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Velocity: {velocity:.2f} m/s", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"FPS: {fps:.2f}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


    if decision in ["STOP", "EMERGENCY STOP"]:
        if time.time() - blink_timer > 0.5:
            blink_state = not blink_state
            blink_timer = time.time()

        if blink_state:
            cv2.putText(frame, "!OBSTACLE DETECTED!",
                        (w // 2 - 220, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 3)


    cv2.imshow("Drone HUD View", frame)
    cv2.imshow("Depth Map", depth_colored)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
