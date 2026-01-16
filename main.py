import cv2
import mediapipe as mp
import winsound
import time
from collections import deque

# ===== MEDIAPIPE =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def finger_open(tip, pip):
    return tip.y < pip.y

# ===== STATE =====
gesture_buffer = deque(maxlen=3)   # smoothing
stable_gesture = None
last_spoken = None
last_time = 0
COOLDOWN = 1.5

# ===== WARNA KOTAK =====
COLORS = {
    "Rock Sign": (255, 0, 0),      # Biru
    "Fist": (0, 0, 255),           # Merah
    "Open Palm": (0, 255, 0),      # Hijau
    "Thumbs Up": (0, 255, 255),    # Kuning
    "No Hand": (180, 180, 180)     # Abu-abu
}

# ===== MAIN LOOP =====
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = "No Hand"
    sound = None
    box_color = COLORS["No Hand"]

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm = hand.landmark

            thumb_tip, thumb_ip = lm[4], lm[3]
            index_open  = finger_open(lm[8], lm[6])
            middle_open = finger_open(lm[12], lm[10])
            ring_open   = finger_open(lm[16], lm[14])
            pinky_open  = finger_open(lm[20], lm[18])

            if index_open and middle_open and ring_open and pinky_open:
                gesture = "Open Palm"
                sound = "is_khathir.wav"

            elif index_open and not middle_open and not ring_open and pinky_open:
                gesture = "Rock Sign"
                sound = "hello.wav"

            elif thumb_tip.y < thumb_ip.y and not index_open and not middle_open and not ring_open and not pinky_open:
                gesture = "Thumbs Up"
                sound = "thank_you.wav"

            elif not index_open and not middle_open and not ring_open and not pinky_open:
                gesture = "Fist"
                sound = "my_name.wav"

            # ===== SMOOTHING =====
            gesture_buffer.append(gesture)
            if gesture_buffer.count(gesture) == gesture_buffer.maxlen:
                stable_gesture = gesture
            else:
                stable_gesture = None

            # ===== DRAW LANDMARK =====
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # ===== BOUNDING BOX =====
            h, w, _ = frame.shape
            x_list = [int(l.x * w) for l in hand.landmark]
            y_list = [int(l.y * h) for l in hand.landmark]

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            box_color = COLORS.get(gesture, COLORS["No Hand"])

            cv2.rectangle(frame,
                          (xmin - 20, ymin - 20),
                          (xmax + 20, ymax + 20),
                          box_color,
                          3)

            cv2.putText(frame, stable_gesture if stable_gesture else "Detecting...",
                        (xmin, ymin - 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        box_color,
                        2)

    # ===== PLAY SOUND (STABLE ONLY) =====
    now = time.time()
    if stable_gesture and stable_gesture != last_spoken and now - last_time > COOLDOWN:
        winsound.PlaySound(sound, winsound.SND_FILENAME | winsound.SND_ASYNC)
        last_spoken = stable_gesture
        last_time = now

    # ===== DISPLAY =====
    cv2.putText(frame, f"Gesture: {stable_gesture if stable_gesture else 'Detecting'}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                box_color,
                2)

    cv2.imshow("Gesture Sound Detection", frame)

    if cv2.waitKey(1) & 0xFF in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()
