import cv2
import dlib
import numpy as np
from imutils import face_utils
from playsound import playsound
from utils.eye_aspect_ratio import eye_aspect_ratio

EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 20

COUNTER = 0
ALARM_ON = False

detector = dlib.get_frontal_face_detector()

predictor = dlib.shape_predictor("models\shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    frame = cv2.resize(frame, (640,480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray, 0)

    for face in faces:

        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        if ear < EAR_THRESHOLD:

            COUNTER += 1

            if COUNTER >= EAR_CONSEC_FRAMES:

                cv2.putText(frame, "DROWSINESS ALERT!", (200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                if not ALARM_ON:
                    ALARM_ON = True
                    playsound("alarm.wav")

        else:
            COUNTER = 0
            ALARM_ON = False

        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0,255,0), 1)

    cv2.imshow("Driver Drowsiness Detection", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()