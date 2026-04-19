"""
Simple script to collect sign language training data
Shows 10 camera frames per sign with consistent landmark extraction
"""
import cv2
import csv
import mediapipe as mp
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# Clear old data or append
MODE = input("Enter 'new' to create fresh dataset or 'append' to add to existing: ").strip().lower()
if MODE == 'new':
    with open('landmarks.csv', 'w', newline='') as f:
        f.write('')  # Clear file
    print("✓ Cleared old landmarks.csv")

cap = cv2.VideoCapture(0)
signs = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [str(i) for i in range(10)]

for sign in signs:
    print(f"\n📍 Collecting: {sign}")
    print(f"   Show the sign '{sign}' to the camera")
    print(f"   Press SPACE when ready, then 'c' to capture 10 frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Draw text
        cv2.putText(frame, f"SIGN: {sign}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        cv2.putText(frame, "Press SPACE then 'c' to capture", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Collect Training Data', frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Space to start
            print("   Starting capture in 2 seconds...")
            cv2.putText(frame, "READY TO CAPTURE", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.imshow('Collect Training Data', frame)
            cv2.waitKey(2000)
            break
    
    # Capture 10 frames
    captured = 0
    while captured < 10:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            
            # Extract first 14 landmarks with x, y, z (42 features)
            data = []
            for lm in landmarks.landmark[:14]:
                data.extend([lm.x, lm.y, lm.z])
            
            # Save to CSV
            with open('landmarks.csv', 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(data + [sign])
            
            captured += 1
            print(f"   ✓ Frame {captured}/10 saved")
            
            # Draw landmarks on frame
            h, w, _ = frame.shape
            for lm in landmarks.landmark[:14]:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        
        cv2.imshow('Collect Training Data', frame)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break
    
    print(f"   ✅ Completed {sign}!")

cap.release()
cv2.destroyAllWindows()
print("\n✅ Data collection complete! Run: python train_landmarks.py")
