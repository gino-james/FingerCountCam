import cv2
import mediapipe as mp
import pyttsx3

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)   # Speed of speech
engine.setProperty('volume', 1.0) # Volume (0.0 to 1.0)

cap = cv2.VideoCapture(0)

tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Little tips
last_count = -1  # To detect changes

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    finger_count = 0

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = []
            h, w, c = img.shape
            for id, lm in enumerate(handLms.landmark):
                lmList.append((int(lm.x * w), int(lm.y * h)))

            if lmList:
                # Thumb: compare x positions
                if lmList[tip_ids[0]][0] > lmList[tip_ids[0] - 1][0]:
                    finger_count += 1

                # Other fingers: compare y positions
                for idx in range(1, 5):
                    if lmList[tip_ids[idx]][1] < lmList[tip_ids[idx] - 2][1]:
                        finger_count += 1

            # Display finger count
            cv2.putText(img, f'Fingers: {finger_count}', (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 2)

            # Draw landmarks
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    # 🔊 Speak only when finger count changes
    if finger_count != last_count and finger_count > 0:
        engine.say(f"{finger_count} finger{'s' if finger_count > 1 else ''}")
        engine.runAndWait()
        last_count = finger_count

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
