import time
import numpy as np
import cv2
from dataclasses import dataclass
from ultralytics import YOLO
from gpiozero import Motor
from picamera2 import Picamera2

# =========================================================
# 0) PARAMETERS
# =========================================================

# --- Hardware Pins (VERIFY THESE MATCH YOUR WIRING) ---
MOTOR_L_FWD = 4
MOTOR_L_BWD = 14
MOTOR_R_FWD = 17
MOTOR_R_BWD = 27

# --- Camera ---
FRAME_W, FRAME_H = 640, 480
ROI_TOP = int(FRAME_H * 0.55) # Ignore top 55%

# --- HSV Thresholds ---
# (Make sure these match your specific track lighting!)
YELLOW_LO = (15, 80, 80)
YELLOW_HI = (40, 255, 255)
WHITE_LO = (0, 0, 180)   
WHITE_HI = (179, 60, 255) 

# --- Edge/Hough (Curve Sensitive) ---
CANNY_LO, CANNY_HI = 40, 120
HOUGH_RHO, HOUGH_THETA, HOUGH_THRESH = 1, np.pi/180, 15
HOUGH_MIN_LINE, HOUGH_MAX_GAP = 15, 40

# --- Control Logic ---
LANE_WIDTH_PX = 280      # Distance between yellow/white in pixels
LOOKAHEAD_Y = FRAME_H - 80 # New: Look slightly ahead, not just at bottom
LANE_MEMORY_FRAMES = 12  # New: How many frames to drive "blind" in a curve

KP_LANE, KD_LANE = 0.0045, 0.0025 # Slightly more aggressive for curves
MAX_TURN = 0.60          # Increased to allow sharper turns

KP_AVOID, KD_AVOID = 0.0060, 0.0020
MAX_AVOID = 0.50

BASE_SPEED = 0.32        # Keep manageable speed
MIN_SPEED = 0.20
CURVE_SLOW_K = 0.003     # Slow down more on sharp turns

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
    if left >= 0: motor_left.forward(left)
    else: motor_left.backward(-left)
    if right >= 0: motor_right.forward(right)
    else: motor_right.backward(-right)

class PD:
    def __init__(self, kp, kd, out_clip): 
        self.kp, self.kd, self.out_clip = kp, kd, out_clip
        self.last_err, self.last_t = 0.0, time.time()
    def step(self, err):
        t = time.time(); dt = max(t - self.last_t, 1e-3)
        out = float(np.clip(self.kp * err + self.kd * (err - self.last_err)/dt, -self.out_clip, self.out_clip))
        self.last_err, self.last_t = err, t
        return out

class Kalman2D:
    def __init__(self, x, y): 
        self.x, self.P = np.array([x, y, 0, 0], dtype=np.float32), np.eye(4, dtype=np.float32)*10
    def predict(self, dt): 
        F=np.eye(4, dtype=np.float32); F[0,2]=dt; F[1,3]=dt
        self.x=F@self.x; self.P=F@self.P@F.T + np.eye(4, dtype=np.float32)*KALMAN_Q
    def update(self, mx, my): 
        H=np.zeros((2,4), dtype=np.float32); H[0,0]=1; H[1,1]=1
        y=np.array([mx, my], dtype=np.float32)-(H@self.x); S=H@self.P@H.T + np.eye(2, dtype=np.float32)*KALMAN_R
        K=self.P@H.T@np.linalg.inv(S); self.x+=K@y; self.P=(np.eye(4)-K@H)@self.P
    @property
    def pos(self): return float(self.x[0]), float(self.x[1])

@dataclass
class Track: tid: int; kf: Kalman2D; bbox: tuple; cls_name: str; age: int=0

def iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area = (boxA[2]-boxA[0])*(boxA[3]-boxA[1]) + (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return inter / (area - inter + 1e-6) if inter > 0 else 0


# =========================================================
# 2) VISION PIPELINE (UPDATED FOR CURVES)
# =========================================================
def process_lanes(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask_y = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    mask_w = cv2.inRange(hsv, WHITE_LO, WHITE_HI)
    
    # ROI
    mask_y[:ROI_TOP, :] = 0
    mask_w[:ROI_TOP, :] = 0
    
    # Use slight blur to connect dashed lines better
    mask_w = cv2.GaussianBlur(mask_w, (5,5), 0)
    
    lines_y = cv2.HoughLinesP(mask_y, 1, np.pi/180, 20, minLineLength=20, maxLineGap=50)
    lines_w = cv2.HoughLinesP(mask_w, 1, np.pi/180, 20, minLineLength=20, maxLineGap=50)
    return lines_y, lines_w

def get_x_at_y(lines, target_y):
    """
    Calculates the average X position of lines at a specific Y height.
    Filters out lines that are too horizontal (but allows curves).
    """
    if lines is None: return None
    
    x_points = []
    for l in lines[:, 0]:
        x1, y1, x2, y2 = l
        
        # Avoid division by zero
        dy = y2 - y1
        if abs(dy) < 5: continue # Ignore purely horizontal lines
        
        dx = x2 - x1
        m_inv = dx / dy # Inverse slope (run/rise)
        
        # Filter: Ignore lines that are TOO flat (noise), but allow angled curve lines
        # abs(m_inv) > 5 means the line is moving 5 pixels sideways for every 1 pixel up
        if abs(m_inv) > 6.0: continue 
        
        # Calculate X at the target Y
        # x - x1 = m_inv * (y - y1) -> x = m_inv*(y-y1) + x1
        x_target = m_inv * (target_y - y1) + x1
        x_points.append(x_target)
        
    if not x_points: return None
    return np.mean(x_points)

def get_smart_lane_center(lines_y, lines_w, cx):
    """
    Robust logic:
    1. Try to find both lines at LOOKAHEAD_Y.
    2. If missing one, use LANE_WIDTH_PX to estimate it.
    """
    x_yellow = get_x_at_y(lines_y, LOOKAHEAD_Y)
    x_white = get_x_at_y(lines_w, LOOKAHEAD_Y)

    # Sanity check: Yellow should be on right, White on left
    if x_yellow and x_yellow < cx - 150: x_yellow = None # Reject if yellow is too far left
    if x_white and x_white > cx + 150: x_white = None    # Reject if white is too far right

    if x_yellow is not None and x_white is not None:
        return (x_yellow + x_white) / 2
    elif x_yellow is not None:
        return x_yellow - (LANE_WIDTH_PX / 2)
    elif x_white is not None:
        return x_white + (LANE_WIDTH_PX / 2)
    
    return None # No lane found


# =========================================================
# 3) MIO LOGIC (IN-LANE)
# =========================================================
def get_mio_in_lane(tracks):
    """
    Returns the closest object roughly in the center of screen.
    """
    if not tracks: return None
    
    # Define approximate lane boundaries based on screen center
    xL = (FRAME_W/2) - (LANE_WIDTH_PX/1.8)
    xR = (FRAME_W/2) + (LANE_WIDTH_PX/1.8)

    candidates = []
    for tr in tracks:
        obj_x = tr.kf.pos[0]
        if (obj_x > xL) and (obj_x < xR):
            candidates.append(tr)
    
    if not candidates: return None
    # Return largest Y (closest to bottom)
    return max(candidates, key=lambda tr: tr.bbox[3])


# =========================================================
# 4) MAIN LOOP
# =========================================================
def main():
    print("Initializing Camera...")
    picam2 = Picamera2()
    config = picam2.create_video_configuration(main={"size": (FRAME_W, FRAME_H), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()

    print("Loading YOLO...")
    try:
        model = YOLO("yolo11n.pt") 
    except:
        model = YOLO("yolov8n.pt")

    lane_pd = PD(KP_LANE, KD_LANE, MAX_TURN)
    avoid_pd = PD(KP_AVOID, KD_AVOID, MAX_AVOID)

    tracks, next_id = [], 1
    last_time = time.time()
    
    # --- MEMORY VARIABLES ---
    last_good_lane_center = FRAME_W / 2
    frames_since_valid_lane = 0

    print("ROBOT READY. Press q to quit.")

    try:
        while True:
            # 1. Capture
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            dt = max(time.time() - last_time, 1e-3)
            last_time = time.time()

            # 2. Process Lane
            lines_y, lines_w = process_lanes(frame_bgr)
            curr_lane_center = get_smart_lane_center(lines_y, lines_w, FRAME_W*0.5)

            # --- MEMORY LOGIC FOR CURVES ---
            if curr_lane_center is not None:
                # We see the lane! Update memory.
                last_good_lane_center = curr_lane_center
                frames_since_valid_lane = 0
            else:
                # We lost the lane (maybe a sharp curve).
                frames_since_valid_lane += 1
                
                if frames_since_valid_lane < LANE_MEMORY_FRAMES:
                    # Use MEMORY
                    curr_lane_center = last_good_lane_center
                    cv2.putText(frame_bgr, "MEMORY MODE", (10, 50), 0, 0.7, (0, 165, 255), 2)
                else:
                    # Lost for too long -> Safety Stop
                    curr_lane_center = None

            # 3. Process Objects (YOLO)
            results = model.predict(frame_bgr, verbose=False, conf=0.4)[0]
            dets = []
            if results.boxes:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    name = results.names[cls_id]
                    if name in OBSTACLE_CLASSES:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        dets.append((name, 0.0, (x1, y1, x2, y2)))
            
            # 4. Update Tracking
            for tr in tracks: tr.kf.predict(dt); tr.age += 1
            used = set()
            for tr in tracks:
                best_i, best_j = 0, -1
                for j, d in enumerate(dets):
                    if j not in used:
                        v = iou(tr.bbox, d[2])
                        if v > best_i: best_i, best_j = v, j
                if best_j >= 0 and best_i >= IOU_MATCH_THRESH:
                    tr.kf.update(0.5*(dets[best_j][2][0]+dets[best_j][2][2]), 0.5*(dets[best_j][2][1]+dets[best_j][2][3]))
                    tr.bbox, tr.cls_name, tr.age = dets[best_j][2], dets[best_j][0], 0
                    used.add(best_j)
            for j, d in enumerate(dets):
                if j not in used:
                    tracks.append(Track(next_id, Kalman2D(0.5*(d[2][0]+d[2][2]), 0.5*(d[2][1]+d[2][3])), d[2], d[0]))
                    next_id += 1
            tracks = [tr for tr in tracks if tr.age <= MAX_TRACK_AGE]

            # 5. Get MIO
            mio = get_mio_in_lane(tracks)

            # 6. Control Logic
            speed, turn = 0.0, 0.0

            if curr_lane_center is not None:
                # Lane Keeping
                err = (FRAME_W/2) - curr_lane_center
                steer_lane = lane_pd.step(err)

                # Obstacle Avoidance
                steer_avoid, prox = 0.0, 0.0
                if mio:
                    mx = mio.kf.pos[0]
                    lat_dist = mx - (FRAME_W/2)
                    bottom = mio.bbox[3]
                    if bottom > SLOW_BOTTOMY:
                        prox = min(1.0, (bottom - SLOW_BOTTOMY)/(STOP_BOTTOMY - SLOW_BOTTOMY))
                    steer_avoid = -avoid_pd.step(lat_dist * prox)
                
                turn = np.clip(steer_lane + steer_avoid, -MAX_TURN, MAX_TURN)
                speed = BASE_SPEED - (CURVE_SLOW_K * abs(err))
                if prox > 0: speed *= (1.0 - 0.8 * prox)
                
                if mio and mio.bbox[3] >= STOP_BOTTOMY:
                    speed = 0.0
                    cv2.putText(frame_bgr, "STOP: OBSTACLE", (FRAME_W//2 - 50, FRAME_H//2), 0, 1, (0,0,255), 3)

                speed = max(speed, MIN_SPEED) if speed > 0.01 else 0.0

            else:
                cv2.putText(frame_bgr, "LANE LOST", (10, 100), 0, 1, (0,0,255), 3)

            # 7. Drive
            l_val = speed - turn
            r_val = speed + turn
            set_motor_speeds(l_val, r_val)

            # 8. Visualization
            if lines_y is not None:
                for l in lines_y[:, 0]: cv2.line(frame_bgr, (l[0], l[1]), (l[2], l[3]), (0, 255, 255), 2)
            if lines_w is not None:
                for l in lines_w[:, 0]: cv2.line(frame_bgr, (l[0], l[1]), (l[2], l[3]), (255, 255, 255), 2)
            
            # Show "Lookahead" center point (Blue Dot)
            if curr_lane_center is not None:
                cv2.circle(frame_bgr, (int(curr_lane_center), int(LOOKAHEAD_Y)), 10, (255, 0, 0), -1)

            # Draw Objects
            for tr in tracks:
                x1, y1, x2, y2 = map(int, tr.bbox)
                color = (0, 255, 255) if mio and tr.tid == mio.tid else (0, 255, 0)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
                if mio and tr.tid == mio.tid: cv2.putText(frame_bgr, "MIO", (x1, y1-10), 0, 0.8, color, 2)

            cv2.imshow("RPi Lane Assist", frame_bgr)
            if cv2.waitKey(1) == ord('q'): break

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        motor_left.stop(); motor_right.stop(); picam2.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
