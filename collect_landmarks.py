import cv2
import csv
import time
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

label = input("Enter label (A-Z or 0-9): ")
file = "landmarks.csv"

print("Auto capture FAST mode ON... (Press q to quit)")

count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract only first 14 landmarks with x, y, z coordinates (matching app.py)
            data = []
            for lm in hand_landmarks.landmark[:14]:
                data.append(lm.x)
                data.append(lm.y)
                data.append(lm.z)

            # ⚡ FAST capture (0.05 sec)
            if time.time() - start_time > 0.05:
                with open(file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(data + [label])

                count += 1
                start_time = time.time()

    cv2.putText(frame, f"{label}: {count}", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Fast Capture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()