#!/usr/bin/env python3
"""
MediaPipe + OpenCV test (no audio): confirm camera and hand detection work without audio.
Press 'q' to quit.
"""
import cv2
import mediapipe as mp
import time

print("Starting MediaPipe + OpenCV test (no audio)...")

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open webcam. Exiting.")
    exit(1)

print("Webcam opened successfully.")

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands_processor = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

print("MediaPipe Hands initialized.")
frame_count = 0
start_time = time.time()

try:
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read frame.")
            break

        frame_count += 1

        # Convert BGR to RGB and detect hands
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands_processor.process(img_rgb)

        # Draw on a copy
        display_img = img.copy()

        if results.multi_hand_landmarks:
            for hand_index, handlm in enumerate(results.multi_hand_landmarks):
                # Count detected landmarks
                num_landmarks = len(handlm.landmark)
                cv2.putText(
                    display_img,
                    f"Hand {hand_index}: {num_landmarks} landmarks",
                    (50, 50 + hand_index * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        # Display frame count and FPS
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(
            display_img,
            f"Frames: {frame_count} | FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow("MediaPipe + OpenCV Test", display_img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User pressed 'q'. Exiting...")
            break

except Exception as e:
    print(f"Exception occurred: {e}")
    import traceback
    traceback.print_exc()

finally:
    print("Cleaning up...")
    cap.release()
    cv2.destroyAllWindows()
    print("Test completed.")
