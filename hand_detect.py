import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from datetime import datetime

# -----------------------------
# LOAD MODELS
# -----------------------------
yolo = YOLO("yolov8n.pt")

mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

face = mp_face.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

window_name = "AI Driver Monitor + Gesture + Object"
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name,
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

# -----------------------------
# COLORS
# -----------------------------
DARK_RED = (0,0,139)
SHADOW   = (0,0,0)

# -----------------------------
# FUNCTIONS
# -----------------------------
def eye_closed_ratio(landmarks, eye_ids, w, h):
    pts = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in eye_ids]
    v = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    hdist = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return v / hdist if hdist != 0 else 0

LEFT_EYE  = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]

tips = [4,8,12,16,20]

def fingers_up(lm):
    f=[]
    f.append(1 if lm[4][0] > lm[3][0] else 0)
    for i in range(1,5):
        f.append(1 if lm[tips[i]][1] < lm[tips[i]-2][1] else 0)
    return f

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not detected")
        break

    frame = cv2.flip(frame,1)
    h,w,_ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -----------------------------
    # 1️⃣ OBJECT DETECTION
    # -----------------------------
    results = yolo(frame, verbose=False, conf=0.4)
    frame = results[0].plot()

    # -----------------------------
    # 2️⃣ FACE + EYE STATE
    # -----------------------------
    face_res = face.process(rgb)
    eye_state = "NO FACE"

    if face_res.multi_face_landmarks:
        for f_landmarks in face_res.multi_face_landmarks:
            left_ratio  = eye_closed_ratio(f_landmarks.landmark, LEFT_EYE, w, h)
            right_ratio = eye_closed_ratio(f_landmarks.landmark, RIGHT_EYE, w, h)
            ratio = (left_ratio + right_ratio)/2

            if ratio < 0.20:
                eye_state = "EYES CLOSED"
            else:
                eye_state = "EYES OPEN"

    # -----------------------------
    # 3️⃣ HAND GESTURE
    # -----------------------------
    hand_res = hands.process(rgb)
    gesture = "NO HAND"

    if hand_res.multi_hand_landmarks:
        for hand in hand_res.multi_hand_landmarks:

            lm=[]
            for id,p in enumerate(hand.landmark):
                lm.append([int(p.x*w), int(p.y*h)])

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            f = fingers_up(lm)

            if f == [0,0,0,0,0]:
                gesture = "FIST"
            elif f == [1,1,1,1,1]:
                gesture = "OPEN PALM"
            elif f == [0,1,1,0,0]:
                gesture = "PEACE"
            elif f == [0,0,1,0,0]:
                gesture = "KHANKI_MHADA_SWASTIK"
            elif f == [1,0,0,0,0]:
                gesture = "THUMBS UP"
            elif f == [1,1,0,0,1]:
                gesture = "YO YO...!"
            elif f == [0,1,1,1,0]:
                gesture = "THREE IDIOTS"
            else:
                gesture = "HAND"

    # -----------------------------
    # 4️⃣ LEFT LABELS
    # -----------------------------
    cv2.putText(frame, eye_state, (32,42),
                cv2.FONT_HERSHEY_SIMPLEX,1,SHADOW,3)
    cv2.putText(frame, eye_state, (30,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,DARK_RED,2)

    cv2.putText(frame, gesture, (32,82),
                cv2.FONT_HERSHEY_SIMPLEX,1,SHADOW,3)
    cv2.putText(frame, gesture, (30,80),
                cv2.FONT_HERSHEY_SIMPLEX,1,DARK_RED,2)

    # -----------------------------
    # 5️⃣ SMALL DATE & TIME (RIGHT)
    # -----------------------------
    now = datetime.now()
    time_text = now.strftime("%H:%M:%S")
    date_text = now.strftime("%d-%m-%Y")

    FONT_SCALE = 0.5
    THICKNESS = 1

    time_size = cv2.getTextSize(time_text,
                                cv2.FONT_HERSHEY_SIMPLEX,
                                FONT_SCALE,
                                THICKNESS)[0]

    date_size = cv2.getTextSize(date_text,
                                cv2.FONT_HERSHEY_SIMPLEX,
                                FONT_SCALE,
                                THICKNESS)[0]

    time_x = w - time_size[0] - 15
    date_x = w - date_size[0] - 15

    cv2.putText(frame, date_text, (date_x+1,26),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE, SHADOW, 2)
    cv2.putText(frame, time_text, (time_x+1,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE, SHADOW, 2)

    cv2.putText(frame, date_text, (date_x,25),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE, DARK_RED, THICKNESS)
    cv2.putText(frame, time_text, (time_x,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE, DARK_RED, THICKNESS)

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()