import time
from gpiozero import Motor

# ==============================================================================
# PIN CONFIGURATION (Based on your image)
# ==============================================================================
# We don't know which is Left or Right yet, so we call them Pair A and Pair B.
# Pair A uses GPIO 17 and 27
# Pair B uses GPIO 23 and 24

motor_pair_A = Motor(forward=17, backward=27)
motor_pair_B = Motor(forward=23, backward=24)

def test_motors():
    print("------------------------------------------------")
    print("⚠️  WARNING: Keep hands clear of wheels.")
    print("   The robot should be OFF the ground.")
    print("------------------------------------------------")
    time.sleep(1)

    # --- TEST PAIR A (GPIO 17 & 27) ---
    print("\n1. Testing PAIR A (GPIO 17 & 27)...")
    print("   Command: FORWARD")
    motor_pair_A.forward(0.6)  # 60% speed
    time.sleep(2)
    motor_pair_A.stop()
    
    time.sleep(0.5)
    
    print("   Command: BACKWARD")
    motor_pair_A.backward(0.6)
    time.sleep(2)
    motor_pair_A.stop()

    print("   > Pair A Test Complete.")
    time.sleep(1)

    # --- TEST PAIR B (GPIO 23 & 24) ---
    print("\n2. Testing PAIR B (GPIO 23 & 24)...")
    print("   Command: FORWARD")
    motor_pair_B.forward(0.6)
    time.sleep(2)
    motor_pair_B.stop()

    time.sleep(0.5)

    print("   Command: BACKWARD")
    motor_pair_B.backward(0.6)
    time.sleep(2)
    motor_pair_B.stop()

    print("   > Pair B Test Complete.")
    print("\n------------------------------------------------")
    print("TEST FINISHED. Please note down what moved!")
    print("------------------------------------------------")

if __name__ == "__main__":
    try:
        test_motors()
    except KeyboardInterrupt:
        print("\nSTOPPING...")
    finally:
        motor_pair_A.close()
        motor_pair_B.close()
