import cv2
import dlib
import numpy as np
import time
from collections import deque
from imutils import face_utils
from playsound import playsound

# ================== GRAPH ==================
ear_values = deque(maxlen=50)

# ================== DYNAMIC THRESHOLD ==================
EAR_THRESHOLD = 0
MOUTH_THRESHOLD = 0.6

calibration_frames = []
calibration_done = False
start_time = time.time()

# ================== COUNTERS ==================
COUNTER = 0
MOUTH_COUNTER = 0

EYE_ALARM = False

score = 100

# ================== MODELS ==================
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("models\\shape_predictor_68_face_landmarks.dat")

# ================== LANDMARK INDEX ==================
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# ================== CAMERA ==================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]

        # ================== EAR ==================
        leftEAR = np.linalg.norm(leftEye[1] - leftEye[5]) + np.linalg.norm(leftEye[2] - leftEye[4])
        leftEAR /= (2.0 * np.linalg.norm(leftEye[0] - leftEye[3]))

        rightEAR = np.linalg.norm(rightEye[1] - rightEye[5]) + np.linalg.norm(rightEye[2] - rightEye[4])
        rightEAR /= (2.0 * np.linalg.norm(rightEye[0] - rightEye[3]))

        ear = (leftEAR + rightEAR) / 2.0
        ear = round(ear, 3)

        # ================== CALIBRATION ==================
        if not calibration_done:
            calibration_frames.append(ear)

            if time.time() - start_time > 3:
                avg_ear = np.mean(calibration_frames)
                EAR_THRESHOLD = avg_ear * 0.75
                calibration_done = True
        else:
            EAR_THRESHOLD = 0.9 * EAR_THRESHOLD + 0.1 * (ear * 0.75)

        # ================== FAST RESPONSE ==================
        EAR_CONSEC_FRAMES = 10   # 🔥 pehle 30 tha → ab fast alert

        # ================== GRAPH ==================
        ear_values.append(ear)

        graph = np.zeros((100, 300, 3), dtype=np.uint8)

        for i in range(1, len(ear_values)):
            x1 = int((i - 1) * (300 / len(ear_values)))
            y1 = int(100 - ear_values[i - 1] * 200)

            x2 = int(i * (300 / len(ear_values)))
            y2 = int(100 - ear_values[i] * 200)

            color = (0, 255, 0) if ear_values[i] > EAR_THRESHOLD else (0, 0, 255)
            cv2.line(graph, (x1, y1), (x2, y2), color, 2)

        frame[380:480, 340:640] = graph

        # ================== EYE ALERT ==================
        if calibration_done and ear < EAR_THRESHOLD:
            COUNTER += 1

            if COUNTER >= EAR_CONSEC_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!", (150, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if not EYE_ALARM:
                    EYE_ALARM = True
                    playsound("alarm.wav")

                score -= 1
        else:
            COUNTER = 0
            EYE_ALARM = False

        # ================== MAR ==================
        A = np.linalg.norm(mouth[2] - mouth[10])
        B = np.linalg.norm(mouth[4] - mouth[8])
        C = np.linalg.norm(mouth[0] - mouth[6])

        mar = (A + B) / (2.0 * C)
        mar = round(mar, 3)

        # fast yawning detection
        if mar > MOUTH_THRESHOLD:
            MOUTH_COUNTER += 1

            if MOUTH_COUNTER >= 10:
                cv2.putText(frame, "YAWNING ALERT!", (150, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                score -= 0.5
        else:
            MOUTH_COUNTER = 0

        # ================== 🔥 DRAW CONTOURS (IMPORTANT FIX) ==================
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (255, 255, 0), 1)

        # ================== TEXT ==================
        cv2.putText(frame, f"EAR: {ear}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(frame, f"EAR TH: {EAR_THRESHOLD:.3f}", (300, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.putText(frame, f"MAR: {mar}", (300, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        cv2.putText(frame, f"Score: {int(score)}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()