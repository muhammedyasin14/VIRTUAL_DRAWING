import cv2
import mediapipe as mp
import numpy as np

# ------------ FULLSCREEN ------------
cv2.namedWindow("Air Canvas", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Air Canvas", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ------------ CAMERA ------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)   # important for mediapipe speed

# ------------ MEDIAPIPE ------------
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    model_complexity=0,            # FASTER
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# ------------ CANVAS ------------
canvas = None
prev_x, prev_y = 0, 0

colors = [(255,0,255),(255,0,0),(0,255,0),(0,255,255),(0,0,0)]
names = ["Purple","Blue","Green","Yellow","Eraser"]
current_color = colors[0]

def fingers_up(hand):
    return [
        hand.landmark[8].y < hand.landmark[6].y,
        hand.landmark[12].y < hand.landmark[10].y
    ]

def draw_palette(img):
    h, w, _ = img.shape
    bw = w // len(colors)
    for i, c in enumerate(colors):
        x1 = i * bw
        x2 = (i + 1) * bw
        cv2.rectangle(img, (x1, 0), (x2, 60), c, -1)
        cv2.putText(img, names[i], (x1 + 10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    draw_palette(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)   # <<< IMPORTANT: no lag version

    mode = "NONE"

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)

            up = fingers_up(handLms)
            x = int(handLms.landmark[8].x * w)
            y = int(handLms.landmark[8].y * h)

            if up[0] and up[1]:  # SELECT MODE
                mode = "SELECT"
                prev_x, prev_y = 0, 0

                if y < 60:
                    box = w // len(colors)
                    idx = x // box
                    current_color = colors[idx]

                cv2.circle(frame, (x, y), 20, current_color, cv2.FILLED)

            elif up[0] and not up[1]:  # DRAW MODE
                mode = "DRAW"
                cv2.circle(frame, (x, y), 10, current_color, cv2.FILLED)

                if prev_x == 0:
                    prev_x, prev_y = x, y

                thickness = 40 if current_color == (0,0,0) else 8
                cv2.line(canvas, (prev_x, prev_y), (x, y), current_color, thickness)
                prev_x, prev_y = x, y

            else:
                prev_x, prev_y = 0, 0

    # COMBINE CANVAS
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.putText(frame, f"MODE: {mode}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Air Canvas", frame)
    key = cv2.waitKey(1)

    if key == ord("c"):
        canvas = np.zeros((h, w, 3), np.uint8)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
