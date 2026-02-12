import cv2
import numpy as np
import time
from picamera2 import Picamera2
from gpiozero import Motor
from ultralytics import YOLO

# =========================================================
# 1. CONFIGURATION & PARAMETERS
# =========================================================

# --- Hardware Pins ---
MOTOR_L_FWD = 4
MOTOR_L_BWD = 14
MOTOR_R_FWD = 17
MOTOR_R_BWD = 27

# --- Camera ---
FRAME_W, FRAME_H = 640, 480

# --- Lane Detection ---
# Region of Interest (ROI) - Percentage from the top to mask out
ROI_TOP_PERCENT = 0.5 
# Canny Edge Detector thresholds
CANNY_LO, CANNY_HI = 40, 120
# Hough Transform parameters
HOUGH_THRESH = 50
HOUGH_MIN_LINE = 50
HOUGH_MAX_GAP = 120

# --- PID Controller for Lane Keeping ---
# START WITH THESE LOW VALUES AND TUNE THEM!
KP = 0.0035  # Proportional gain - start low! This is the main tuning parameter.
KI = 0.0001  # Integral gain - helps with steady-state error, keep it very low.
KD = 0.0020  # Derivative gain - helps with oscillations, tune after Kp.
integral = 0.0
previous_error = 0.0

# --- Vehicle Control ---
BASE_SPEED = 0.30  # The car's default speed (0.0 to 1.0)
MAX_TURN_ADJUST = 0.25 # The max value to add/subtract from base_speed for turning

# =========================================================
# 2. INITIALIZATION
# =========================================================

print("Initializing hardware...")
# --- Initialize Motors ---
motor_left = Motor(forward=MOTOR_L_FWD, backward=MOTOR_L_BWD)
motor_right = Motor(forward=MOTOR_R_FWD, backward=MOTOR_R_BWD)

# --- Initialize Camera ---
picam2 = Picamera2()
picam2.preview_configuration.main.size = (FRAME_W, FRAME_H)
picam2.preview_configuration.main.format = "RGB888"
picam2.configure("preview")
picam2.start()
time.sleep(1.0) # Give camera time to warm up
print("Camera ready.")

# --- Load YOLO Model (for a later step) ---
print("Loading YOLO model...")
try:
    model = YOLO("yolo11n.pt") # Make sure you have this file
    print("YOLO model loaded.")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    model = None

# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def set_motor_speeds(left_speed, right_speed):
    """Controls the motors. Speeds are from -1.0 (full reverse) to 1.0 (full forward)."""
    # Clamp speeds to the valid range [-1, 1]
    left_speed = max(-1.0, min(1.0, left_speed))
    right_speed = max(-1.0, min(1.0, right_speed))
    
    if left_speed >= 0:
        motor_left.forward(left_speed)
    else:
        motor_left.backward(-left_speed)

    if right_speed >= 0:
        motor_right.forward(right_speed)
    else:
        motor_right.backward(-right_speed)

def stop_motors():
    """Stops all motors."""
    motor_left.stop()
    motor_right.stop()
    print("Motors stopped.")

# =========================================================
# 4. MAIN LOOP
# =========================================================

last_time = time.time()
stop_motors()

try:
    print("Starting main loop... Press Ctrl+C to stop.")
    while True:
        # --- 1. CAPTURE FRAME ---
        frame = picam2.capture_array()
        
        # --- 2. LANE DETECTION (Robust Method) ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, CANNY_LO, CANNY_HI)

        # Create a mask for the region of interest
        mask = np.zeros_like(edges)
        roi_top = int(FRAME_H * ROI_TOP_PERCENT)
        mask[roi_top:FRAME_H, 0:FRAME_W] = 255
        cropped_edges = cv2.bitwise_and(edges, mask)
        
        # Detect lines using Hough Transform
        lines = cv2.HoughLinesP(cropped_edges, 1, np.pi / 180, HOUGH_THRESH, minLineLength=HOUGH_MIN_LINE, maxLineGap=HOUGH_MAX_GAP)

        left_lines = []
        right_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = (y2 - y1) / (x2 - x1 + 1e-6) # Avoid division by zero
                # Filter lines based on slope to separate left and right
                if abs(slope) > 0.3: # Ignore horizontal-ish lines
                    if slope < 0:
                        left_lines.append(line)
                    else:
                        right_lines.append(line)
        
        # Average the position of the lines
        def get_average_x(lines):
            if len(lines) == 0: return None
            # Get all x coordinates from all lines and average them
            xs = np.array([line[0][0] for line in lines] + [line[0][2] for line in lines])
            return int(np.mean(xs))

        left_x_avg = get_average_x(left_lines)
        right_x_avg = get_average_x(right_lines)

        # Calculate the center of the lane
        lane_center = FRAME_W // 2 # Default to center if no lines found
        if left_x_avg is not None and right_x_avg is not None:
            lane_center = (left_x_avg + right_x_avg) // 2
        elif left_x_avg is not None:
            lane_center = left_x_avg + (LANE_WIDTH_PX // 2) # Estimate based on left line
        elif right_x_avg is not None:
            lane_center = right_x_avg - (LANE_WIDTH_PX // 2) # Estimate based on right line

        # --- 3. OBSTACLE DETECTION (Placeholder for Step 2) ---
        # In the next step, you will uncomment these lines.
        # if model is not None:
        #     results = model.predict(frame, verbose=False, conf=0.5)[0]
        #     # mio = get_mio_in_lane(results, left_x_avg, right_x_avg)
        
        mio = None # For now, we have no obstacles

        # --- 4. CONTROL CALCULATION ---
        dt = time.time() - last_time
        last_time = time.time()
        
        # Calculate error (how far the lane center is from the image center)
        image_center = FRAME_W // 2
        error = image_center - lane_center

        # PID Calculation
        integral += error * dt
        derivative = (error - previous_error) / dt
        previous_error = error
        
        pid_output = (KP * error) + (KI * integral) + (KD * derivative)
        
        # Calculate motor speeds
        turn_adjustment = np.clip(pid_output, -MAX_TURN_ADJUST, MAX_TURN_ADJUST)

        # For differential steering, if we need to turn right (error is positive),
        # we slow down the right motor and speed up the left.
        left_speed = BASE_SPEED + turn_adjustment
        right_speed = BASE_SPEED - turn_adjustment
        
        # --- PLACEHOLDER FOR MIO STOPPING LOGIC (Step 4) ---
        # if mio is not None and mio_is_close:
        #     left_speed = 0.0
        #     right_speed = 0.0

        # --- 5. ACTUATE MOTORS ---
        set_motor_speeds(left_speed, right_speed)

        # --- 6. VISUALIZATION ---
        # Draw detected lines on the original frame for debugging
        if left_lines:
            for line in left_lines: cv2.line(frame, (line[0][0], line[0][1]), (line[0][2], line[0][3]), (0, 0, 255), 3)
        if right_lines:
            for line in right_lines: cv2.line(frame, (line[0][0], line[0][1]), (line[0][2], line[0][3]), (0, 255, 0), 3)
        
        # Draw a line for the lane center and image center
        cv2.line(frame, (lane_center, FRAME_H - 50), (lane_center, FRAME_H), (255, 0, 255), 5)
        cv2.line(frame, (image_center, FRAME_H - 50), (image_center, FRAME_H), (255, 255, 0), 2)
        
        # Display error and speed info
        cv2.putText(frame, f"Error: {int(error)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"L:{left_speed:.2f} R:{right_speed:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Lane Following Robot", frame)
        if cv2.waitKey(1) == ord('q'):
            break

finally:
    # This part will run no matter what, ensuring your robot stops safely
    stop_motors()
    picam2.stop()
    cv2.destroyAllWindows()
    print("Cleanup complete. Program terminated.")
