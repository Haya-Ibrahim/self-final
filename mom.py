import time
import math
import numpy as np
import cv2
from dataclasses import dataclass
from ultralytics import YOLO
from gpiozero import Motor
from picamera2 import Picamera2

# =========================================================
# 0) PARAMETERS
# =========================================================

# --- Hardware Pins ---
MOTOR_L_FWD = 4
MOTOR_L_BWD = 14
MOTOR_R_FWD = 17
MOTOR_R_BWD = 27

# --- Camera ---
FRAME_W, FRAME_H = 320, 240 # Lowered resolution to match PDF recommendation for FPS
ROI_TOP = int(FRAME_H * 0.50) # Focus on lower half

# --- HSV Thresholds (Your tuned values) ---
# Note: The PDF logic processes these masks then runs Canny Edge Detection
YELLOW_LO = (15, 80, 80)
YELLOW_HI = (40, 255, 255)
WHITE_LO = (0, 0, 180)   
WHITE_HI = (179, 60, 255) 

# --- Edge/Hough (From PDF) ---
RHO = 1                  # distance precision in pixels
THETA = np.pi / 180      # angular precision in radians
MIN_THRESHOLD = 10       # minimum number of votes
MIN_LINE_LENGTH = 5      # min length of a line
MAX_LINE_GAP = 5         # max gap between line segments

# --- Control Logic ---
LANE_WIDTH_PX = 140      # Adjusted for 320x240 resolution
LOOKAHEAD_Y = FRAME_H - 50 
LANE_MEMORY_FRAMES = 12  

KP_LANE, KD_LANE = 0.009, 0.005 # Tuned for lower res
MAX_TURN = 0.60          

KP_AVOID, KD_AVOID = 0.0060, 0.0020
MAX_AVOID = 0.50

BASE_SPEED = 0.35        
MIN_SPEED = 0.20
CURVE_SLOW_K = 0.003     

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
# 2) VISION PIPELINE (EXACTLY FROM PDF)
# =========================================================

def detect_edges_canny(frame_bgr):
    """
    Implementation of Section 2.6 Step 3 from PDF.
    Converts to HSV, filters color, then applies Canny Edge Detection.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    
    # Combine your Yellow and White masks to create a binary mask
    mask_y = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    mask_w = cv2.inRange(hsv, WHITE_LO, WHITE_HI)
    mask_combined = cv2.bitwise_or(mask_y, mask_w)
    
    # PDF Section 2.6.3: Detect Edges using Canny
    # "A guideline is to choose boundaries with a ratio of 1:2 or 1:3"
    edges = cv2.Canny(mask_combined, 50, 100)
    
    return edges

def region_of_interest(edges):
    """
    Implementation of Section 2.6 Step 4 from PDF.
    Focuses only on the lower half/trapezoid of the screen.
    """
    height, width = edges.shape
    mask = np.zeros_like(edges)
    
    # Polygon defined as per PDF (lower half focus)
    polygon = np.array([[
        (0, height),
        (0, height // 2),
        (width, height // 2),
        (width, height)
    ]], np.int32)
    
    cv2.fillPoly(mask, polygon, 255)
    cropped_edges = cv2.bitwise_and(edges, mask)
    return cropped_edges

def detect_line_segments(cropped_edges):
    """
    Implementation of Section 2.6 Step 5 from PDF.
    Uses HoughLinesP to find line segments.
    """
    line_segments = cv2.HoughLinesP(
        cropped_edges,
        RHO,
        THETA,
        MIN_THRESHOLD,
        np.array([]),
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP
    )
    return line_segments

def make_points(frame, line):
    """
    Implementation of Section 2.6 Step 6 Helper from PDF.
    Converts slope and intercept back into coordinate points.
    """
    height, width, _ = frame.shape
    slope, intercept = line
    
    y1 = height  # Bottom of the frame
    y2 = int(y1 / 2)  # Middle of the frame (as defined in PDF)

    # Handle vertical lines or errors
    if slope == 0: 
        slope = 0.001
        
    try:
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return [[x1, y1, x2, y2]]
    except OverflowError:
        return None

def average_slope_intercept(frame, line_segments):
    """
    Implementation of Section 2.6 Step 6 from PDF.
    CRITICAL FIX: Uses spatial partitioning (Left/Right regions) 
    to filter noise.
    """
    lane_lines = []
    if line_segments is None:
        return lane_lines

    height, width, _ = frame.shape
    left_fit = []
    right_fit = []

    # PDF Logic: Divide screen into thirds
    boundary = 1/3
    left_region_boundary = width * (1 - boundary)  # Boundary for Left Lane
    right_region_boundary = width * boundary       # Boundary for Right Lane

    for line_segment in line_segments:
        for x1, y1, x2, y2 in line_segment:
            if x1 == x2:
                continue # Skip vertical lines (slope = infinity)
            
            fit = np.polyfit((x1, x2), (y1, y2), 1)
            slope = fit[0]
            intercept = fit[1]

            # PDF Logic: 
            # Left Lane: Slope < 0 AND points are on the left side
            # Right Lane: Slope > 0 AND points are on the right side
            if slope < 0:
                if x1 < left_region_boundary and x2 < left_region_boundary:
                    left_fit.append((slope, intercept))
            else:
                if x1 > right_region_boundary and x2 > right_region_boundary:
                    right_fit.append((slope, intercept))

    # Average the Left fits
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        lane_lines.append(make_points(frame, left_fit_average))
    else:
        lane_lines.append(None) # Maintain order

    # Average the Right fits
    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        lane_lines.append(make_points(frame, right_fit_average))
    else:
        lane_lines.append(None)

    return lane_lines

def get_steering_from_lanes(lane_lines):
    """
    Calculates the center based on the detected PDF lines.
    """
    left_line = lane_lines[0]
    right_line = lane_lines[1]
    
    x_left = None
    x_right = None
    
    # Extract x coordinate at the "Lookahead" point (y2)
    # The Make_Points function returns [[x1, y1, x2, y2]]
    
    if left_line is not None:
        x_left = left_line[0][2] # x2 (upper point)
        
    if right_line is not None:
        x_right = right_line[0][2] # x2 (upper point)
        
    # Calculate Center
    if x_left is not None and x_right is not None:
        return (x_left + x_right) / 2
    elif x_left is not None:
        return x_left + (LANE_WIDTH_PX / 2) # Guess right side
    elif x_right is not None:
        return x_right - (LANE_WIDTH_PX / 2) # Guess left side
        
    return None

# =========================================================
# 3) MIO LOGIC
# =========================================================
def get_mio_in_lane(tracks):
    if not tracks: return None
    xL = (FRAME_W/2) - (LANE_WIDTH_PX/1.8)
    xR = (FRAME_W/2) + (LANE_WIDTH_PX/1.8)
    candidates = []
    for tr in tracks:
        obj_x = tr.kf.pos[0]
        if (obj_x > xL) and (obj_x < xR):
            candidates.append(tr)
    if not candidates: return None
    return max(candidates, key=lambda tr: tr.bbox[3])


# =========================================================
# 4) MAIN LOOP
# =========================================================
def main():
    print("Initializing Camera...")
    picam2 = Picamera2()
    # Updated resolution to 320x240 as suggested in PDF Section 2.6.1 for better FPS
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

            # =========================================================
            # 2. Process Lane (PDF LOGIC INTEGRATION)
            # =========================================================
            
            # A. Edge Detection (PDF Sec 2.6.3)
            edges = detect_edges_canny(frame_bgr)
            
            # B. Region of Interest (PDF Sec 2.6.4)
            cropped_edges = region_of_interest(edges)
            
            # C. Detect Line Segments (PDF Sec 2.6.5)
            line_segments = detect_line_segments(cropped_edges)
            
            # D. Average & Spatial Filter (PDF Sec 2.6.6)
            # This returns [left_line, right_line] where each is [[x1, y1, x2, y2]] or None
            lane_lines = average_slope_intercept(frame_bgr, line_segments)
            
            # E. Calculate Center for Control
            curr_lane_center = get_steering_from_lanes(lane_lines)

            # --- MEMORY LOGIC ---
            if curr_lane_center is not None:
                last_good_lane_center = curr_lane_center
                frames_since_valid_lane = 0
            else:
                frames_since_valid_lane += 1
                if frames_since_valid_lane < LANE_MEMORY_FRAMES:
                    curr_lane_center = last_good_lane_center
                    cv2.putText(frame_bgr, "MEMORY", (10, 50), 0, 0.7, (0, 165, 255), 2)
                else:
                    curr_lane_center = None

            # =========================================================
            # 3. Process Objects (YOLO - KEPT AS IS)
            # =========================================================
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
                err = (FRAME_W/2) - curr_lane_center
                steer_lane = lane_pd.step(err)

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
                    cv2.putText(frame_bgr, "STOP", (int(FRAME_W//2), int(FRAME_H//2)), 0, 1, (0,0,255), 3)

                speed = max(speed, MIN_SPEED) if speed > 0.01 else 0.0

            else:
                cv2.putText(frame_bgr, "LOST", (10, 100), 0, 1, (0,0,255), 3)

            l_val = speed - turn
            r_val = speed + turn
            set_motor_speeds(l_val, r_val)

            # 7. VISUALIZATION
            # Draw LEFT (From PDF Logic) in BLUE
            if lane_lines[0] is not None:
                coords = lane_lines[0][0]
                cv2.line(frame_bgr, (coords[0], coords[1]), (coords[2], coords[3]), (255, 0, 0), 5)
            
            # Draw RIGHT (From PDF Logic) in RED
            if lane_lines[1] is not None:
                coords = lane_lines[1][0]
                cv2.line(frame_bgr, (coords[0], coords[1]), (coords[2], coords[3]), (0, 0, 255), 5)
            
            # Show Center Target
            if curr_lane_center is not None:
                cv2.circle(frame_bgr, (int(curr_lane_center), int(FRAME_H/2)), 10, (0, 255, 255), -1)

            # Draw Objects
            for tr in tracks:
                x1, y1, x2, y2 = map(int, tr.bbox)
                color = (0, 255, 255) if mio and tr.tid == mio.tid else (0, 255, 0)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

            # Show Canny Edges (for debugging, like PDF)
            # cv2.imshow("Edges", cropped_edges) 
            cv2.imshow("RPi Lane Assist", frame_bgr)
            if cv2.waitKey(1) == ord('q'): break

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        motor_left.stop(); motor_right.stop(); picam2.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
