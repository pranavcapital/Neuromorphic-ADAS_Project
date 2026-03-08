import cv2
import numpy as np
import time

def start_neuromorphic_vision():
    # We use CAP_DSHOW to make sure it opens correctly on Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    # Take the first frame to start the comparison
    ret, frame_prev = cap.read()
    if not ret:
        print("Error: Could not access camera.")
        return

    # Convert to grayscale (Black & White) for speed
    gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)

    print("--- NEUROMORPHIC MODE ACTIVE ---")
    print("Ignore the boring stuff. Focus on the movement.")

    while True:
        start_time = time.perf_counter()
        ret, frame_curr = cap.read()
        if not ret: break

        # 1. Convert new frame to grayscale
        gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)

        # 2. THE SECRET SAUCE: Subtract the old image from the new one
        # This removes everything that is NOT moving
        diff = cv2.absdiff(gray_curr, gray_prev)

        # 3. THE SPIKE TRIGGER: Turn movement into bright white pixels
        _, spikes = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        # 4. MEASURE DANGER: How much of the screen is "white"?
        movement_level = np.sum(spikes) / (spikes.shape[0] * spikes.shape[1])

        # 5. THE ALERT: If movement is high, scream "HAZARD"
        if movement_level > 0.05: # 5% of screen
            latency = (time.perf_counter() - start_time) * 1000
            print(f"!!! HAZARD !!! Object detected in {latency:.2f}ms")

        # Display the 'Neuromorphic' view (The Black & White one)
        cv2.imshow('MBRDI Project: Neuromorphic Vision', spikes)
        
        # Update the 'previous' frame for the next loop
        gray_prev = gray_curr

        if cv2.waitKey(1) & 0xFF == ord('e'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_neuromorphic_vision()