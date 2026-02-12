import time
import numpy as np
import cv2
from dataclasses import dataclass
from ultralytics import YOLO
from gpiozero import Motor
from picamera2 import Picamera2

# =========================================================
# 0) PARAMETERS (MATCHING LAPTOP TUNING)
# =========================================================

# --- Hardware Pins ---
MOTOR_L_FWD = 4
MOTOR_L_BWD = 14
MOTOR_R_FWD = 17
MOTOR_R_BWD = 27

# --- Camera ---
FRAME_W, FRAME_H = 640, 480
# Keep BOTTOM 45% (mask top 55% to remove background)
ROI_TOP = int(FRAME_H * 0.55)

# --- HSV Thresholds (From your successful laptop tuning) ---
YELLOW_LO = (15, 80, 80)
YELLOW_HI = (40, 255, 255)
WHITE_LO = (0, 0, 180)
WHITE_HI = (179, 60, 255)

# --- Edge/Hough (Sensitive Mode) ---
CANNY_LO, CANNY_HI = 30, 100
HOUGH_RHO, HOUGH_THETA, HOUGH_THRESH = 1, np.pi / 180, 10
HOUGH_MIN_LINE, HOUGH_MAX_GAP = 10, 30

# --- Control Logic ---
LANE_WIDTH_PX = 260
KP_LANE, KD_LANE = 0.0040, 0.0015
MAX_TURN = 0.40

KP_AVOID, KD_AVOID = 0.0060, 0.0020
MAX_AVOID = 0.50

BASE_SPEED = 0.35
MIN_SPEED = 0.20
CURVE_SLOW_K = 0.002

# --- MIO Logic ---
SLOW_BOTTOMY = int(FRAME_H * 0.70)
STOP_BOTTOMY = int(FRAME_H * 0.88)
OBSTACLE_CLASSES = {"person", "bottle", "chair", "stop sign", "traffic cone", "cup"}

# --- Kalman ---
IOU_MATCH_THRESH = 0.25
MAX_TRACK_AGE = 5
KALMAN_Q = 1e-2
KALMAN_R = 2e-1

# =========================================================
# 1) HARDWARE & HELPER CLASSES
# =========================================================
motor_left = Motor(forward=MOTOR_L_FWD, backward=MOTOR_L_BWD)
motor_right = Motor(forward=MOTOR_R_FWD, backward=MOTOR_R_BWD)


def set_motor_speeds(left: float, right: float):
    left = max(min(left, 1.0), -1.0)
    right = max(min(right, 1.0), -1.0)
    if left >= 0:
        motor_left.forward(left)
    else:
        motor_left.backward(-left)
    if right >= 0:
        motor_right.forward(right)
    else:
        motor_right.backward(-right)


class PD:
    def __init__(self, kp, kd, out_clip):
        self.kp, self.kd, self.out_clip = kp, kd, out_clip
        self.last_err = 0.0
        self.last_t = None  # Initialize as None

    def step(self, err):
        t = time.time()
        if self.last_t is None:
            # First call - no derivative
            self.last_t = t
            self.last_err = err
            return float(np.clip(self.kp * err, -self.out_clip, self.out_clip))

        dt = max(t - self.last_t, 1e-3)
        deriv = (err - self.last_err) / dt
        out = float(np.clip(self.kp * err + self.kd * deriv, -self.out_clip, self.out_clip))
        self.last_err = err
        self.last_t = t
        return out


class Kalman2D:
    def __init__(self, x, y):
        self.x = np.array([x, y, 0, 0], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 10

    def predict(self, dt):
        F = np.eye(4, dtype=np.float32)
        F[0, 2] = dt
        F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.eye(4, dtype=np.float32) * KALMAN_Q

    def update(self, mx, my):
        H = np.zeros((2, 4), dtype=np.float32)
        H[0, 0] = 1
        H[1, 1] = 1
        y = np.array([mx, my], dtype=np.float32) - (H @ self.x)
        S = H @ self.P @ H.T + np.eye(2, dtype=np.float32) * KALMAN_R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x += K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

    @property
    def pos(self):
        return float(self.x[0]), float(self.x[1])


@dataclass
class Track:
    tid: int
    kf: Kalman2D
    bbox: tuple
    cls_name: str
    age: int = 0


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    area = areaA + areaB
    return inter / (area - inter + 1e-6) if inter > 0 else 0


# =========================================================
# 2) VISION PIPELINE (RIGHT LANE BIASED)
# =========================================================
def process_lanes(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask_y = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    mask_w = cv2.inRange(hsv, WHITE_LO, WHITE_HI)

    # ROI: Black out top part to focus on road
    mask_y[:ROI_TOP, :] = 0
    mask_w[:ROI_TOP, :] = 0

    edges_y = cv2.Canny(mask_y, CANNY_LO, CANNY_HI)
    edges_w = cv2.Canny(mask_w, CANNY_LO, CANNY_HI)

    lines_y = cv2.HoughLinesP(edges_y, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESH,
                              minLineLength=HOUGH_MIN_LINE, maxLineGap=HOUGH_MAX_GAP)
    lines_w = cv2.HoughLinesP(edges_w, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESH,
                              minLineLength=HOUGH_MIN_LINE, maxLineGap=HOUGH_MAX_GAP)
    return lines_y, lines_w, mask_y, mask_w


def fit_lines(lines):
    """Extract valid line segments and return (slope, intercept) pairs"""
    if lines is None or len(lines) == 0:
        return []

    candidates = []

    for line in lines[:, 0]:
        x1, y1, x2, y2 = line

        # Skip nearly horizontal lines
        if abs(y2 - y1) < 10:
            continue

        # Calculate slope and intercept
        m = (x2 - x1) / (y2 - y1 + 1e-6)

        # Filter extreme slopes (too vertical/horizontal)
        if abs(m) > 5.0:
            continue

        b = x1 - m * y1
        candidates.append((m, b))

    return candidates


def detect_lane_type(lines_y, lines_w):
    """Detect if lane is dashed based on line segment count and gaps"""
    lane_type = ""

    # Check yellow lane
    if lines_y is not None and len(lines_y) > 0:
        if len(lines_y) > 3:
            lane_type += "Dashed Yellow"
        else:
            lane_type += "Solid Yellow"

    # Check white lane
    if lines_w is not None and len(lines_w) > 0:
        if lane_type:
            lane_type += " | "
        if len(lines_w) > 3:
            lane_type += "Dashed White"
        else:
            lane_type += "Solid White"

    return lane_type if lane_type else "No lanes detected"


def get_right_lane_center(lines_y, lines_w, y_eval, cx):
    """
    STRICT RIGHT LANE LOGIC:
    - Right Boundary: Yellow Line (on the right side of screen)
    - Left Boundary: White Line (on the left of the yellow line)
    Returns: (lane_center_x, left_boundary_x, right_boundary_x)
    """
    fits_y = fit_lines(lines_y)
    fits_w = fit_lines(lines_w)

    x_yellow = None
    x_white = None

    # 1. Find Yellow (RIGHT boundary) - must be on right half
    if fits_y:
        right_cands = [m * y_eval + b for m, b in fits_y
                       if (m * y_eval + b) > cx - 100]
        if right_cands:
            # Take the one closest to center (most conservative)
            x_yellow = min(right_cands, key=lambda x: abs(x - (cx + 100)))

    # 2. Find White (LEFT boundary) - must be left of yellow
    if fits_w:
        limit = x_yellow if x_yellow else cx + 150
        left_cands = [m * y_eval + b for m, b in fits_w
                      if (m * y_eval + b) < limit]
        if left_cands:
            # Take the rightmost white line (closest to center)
            x_white = max(left_cands)

    # 3. Compute Center
    if x_yellow is not None and x_white is not None:
        return 0.5 * (x_yellow + x_white), x_white, x_yellow

    if x_yellow is not None:
        # Only yellow detected - estimate white
        x_white_est = x_yellow - LANE_WIDTH_PX
        return 0.5 * (x_yellow + x_white_est), x_white_est, x_yellow

    if x_white is not None:
        # Only white detected - estimate yellow
        x_yellow_est = x_white + LANE_WIDTH_PX
        return 0.5 * (x_white + x_yellow_est), x_white, x_yellow_est

    # No lanes detected
    return None, None, None


# =========================================================
# 3) MIO LOGIC (FIXED: IN-LANE CHECK)
# =========================================================
def get_mio_in_lane(tracks, xL, xR):
    """
    Returns the closest object ONLY if it is inside the lane boundaries.
    """
    if not tracks:
        return None

    # Use default lane boundaries if not detected
    if xL is None:
        xL = (FRAME_W / 2) - (LANE_WIDTH_PX / 2)
    if xR is None:
        xR = (FRAME_W / 2) + (LANE_WIDTH_PX / 2)

    candidates = []
    for tr in tracks:
        # Check if object center X is within lane boundaries
        obj_x = tr.kf.pos[0]
        # Add buffer for margin of error
        if (obj_x > xL - 30) and (obj_x < xR + 30):
            candidates.append(tr)

    if not candidates:
        return None

    # Return the one with largest Y (closest to camera/bottom)
    return max(candidates, key=lambda tr: tr.bbox[3])


# =========================================================
# 4) MAIN LOOP
# =========================================================
def main():
    print("Initializing Camera...")
    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        main={"size": (FRAME_W, FRAME_H), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(2)  # Camera warm-up

    print("Loading YOLO...")
    try:
        model = YOLO("yolo11n.pt")
    except:
        print("Fallback to yolov8n")
        model = YOLO("yolov8n.pt")

    lane_pd = PD(KP_LANE, KD_LANE, MAX_TURN)
    avoid_pd = PD(KP_AVOID, KD_AVOID, MAX_AVOID)

    tracks = []
    next_id = 1
    last_time = time.time()

    print("ROBOT READY. Press Ctrl+C to stop.")

    try:
        while True:
            # 1. Capture
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            current_time = time.time()
            dt = max(current_time - last_time, 1e-3)
            last_time = current_time

            # 2. Process Lane (Right Lane Bias)
            lines_y, lines_w, mask_y, mask_w = process_lanes(frame_bgr)
            y_eval = FRAME_H - 5
            lane_center, xL, xR = get_right_lane_center(lines_y, lines_w, y_eval, FRAME_W * 0.5)
            lane_type = detect_lane_type(lines_y, lines_w)

            # 3. Process Objects (YOLO)
            results = model.predict(frame_bgr, verbose=False, conf=0.4)[0]
            dets = []
            if results.boxes:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    name = results.names[cls_id]
                    if name in OBSTACLE_CLASSES:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        dets.append((name, 0.0, (float(x1), float(y1), float(x2), float(y2))))

            # 4. Update Tracking with Kalman Filter
            for tr in tracks:
                tr.kf.predict(dt)
                tr.age += 1

            used = set()
            for tr in tracks:
                best_iou = 0
                best_j = -1
                for j, d in enumerate(dets):
                    if j not in used:
                        v = iou(tr.bbox, d[2])
                        if v > best_iou:
                            best_iou = v
                            best_j = j

                if best_j >= 0 and best_iou >= IOU_MATCH_THRESH:
                    # Update existing track
                    cx = 0.5 * (dets[best_j][2][0] + dets[best_j][2][2])
                    cy = 0.5 * (dets[best_j][2][1] + dets[best_j][2][3])
                    tr.kf.update(cx, cy)
                    tr.bbox = dets[best_j][2]
                    tr.cls_name = dets[best_j][0]
                    tr.age = 0
                    used.add(best_j)

            # Create new tracks for unmatched detections
            for j, d in enumerate(dets):
                if j not in used:
                    cx = 0.5 * (d[2][0] + d[2][2])
                    cy = 0.5 * (d[2][1] + d[2][3])
                    tracks.append(Track(next_id, Kalman2D(cx, cy), d[2], d[0]))
                    next_id += 1

            # Remove old tracks
            tracks = [tr for tr in tracks if tr.age <= MAX_TRACK_AGE]

            # 5. Get MIO (CORRECTED: In-Lane Check)
            mio = get_mio_in_lane(tracks, xL, xR)

            # 6. Control Logic
            speed = 0.0
            turn = 0.0

            if lane_center is not None:
                # Lane Keeping
                err = (FRAME_W / 2) - lane_center
                steer_lane = lane_pd.step(err)

                # Obstacle Avoidance (Differential)
                steer_avoid = 0.0
                prox = 0.0

                if mio:
                    mx = mio.kf.pos[0]
                    # Steer AWAY from object
                    lat_dist = mx - (FRAME_W / 2)
                    bottom = mio.bbox[3]

                    if bottom > SLOW_BOTTOMY:
                        prox = min(1.0, (bottom - SLOW_BOTTOMY) / (STOP_BOTTOMY - SLOW_BOTTOMY))

                    steer_avoid = -avoid_pd.step(lat_dist * prox)

                # Combine steering
                turn = np.clip(steer_lane + steer_avoid, -MAX_TURN, MAX_TURN)

                # Calculate speed
                speed = BASE_SPEED - (CURVE_SLOW_K * abs(err))

                # Slow down based on proximity
                if prox > 0:
                    speed *= (1.0 - 0.8 * prox)

                # Stop if MIO is too close
                if mio and mio.bbox[3] >= STOP_BOTTOMY:
                    speed = 0.0
                    print(f"STOP: MIO ({mio.cls_name}) Reached")

                speed = max(speed, MIN_SPEED) if speed > 0.01 else 0.0

            # 7. Drive
            l_val = speed - turn
            r_val = speed + turn
            set_motor_speeds(l_val, r_val)

            # 8. Visualization (FIXED: All requirements met)
            display_frame = frame_bgr.copy()

            # Draw lane lines
            if lines_y is not None:
                for line in lines_y[:, 0]:
                    cv2.line(display_frame, (line[0], line[1]), (line[2], line[3]),
                             (0, 255, 255), 2)  # Yellow in BGR

            if lines_w is not None:
                for line in lines_w[:, 0]:
                    cv2.line(display_frame, (line[0], line[1]), (line[2], line[3]),
                             (255, 255, 255), 2)  # White

            # Draw lane boundaries (dots)
            if xL is not None and xR is not None:
                cv2.circle(display_frame, (int(xL), int(y_eval)), 8, (255, 255, 255), -1)  # White
                cv2.circle(display_frame, (int(xR), int(y_eval)), 8, (0, 255, 255), -1)  # Yellow

            # Draw all tracked objects
            for tr in tracks:
                x1, y1, x2, y2 = map(int, tr.bbox)

                # MIO in YELLOW, others in WHITE
                if mio and tr.tid == mio.tid:
                    color = (0, 255, 255)  # Yellow (BGR) - MIO
                    label = f"MIO: {tr.cls_name}"
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(display_frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                else:
                    color = (255, 255, 255)  # White
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display_frame, tr.cls_name, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Display lane type (REQUIREMENT)
            cv2.putText(display_frame, f"Lane: {lane_type}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Display speed and turn
            cv2.putText(display_frame, f"Speed: {speed:.2f} Turn: {turn:.2f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Show frame
            cv2.imshow("RPi Lane Assist", display_frame)

            if cv2.waitKey(1) == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        motor_left.stop()
        motor_right.stop()
        picam2.stop()
        cv2.destroyAllWindows()
        print("Shutdown complete.")


if __name__ == "__main__":
    main()
