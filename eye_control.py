import cv2
import mediapipe as mp
import serial
import time
import math

# Change COM3 to your Arduino COM port
arduino = serial.Serial('COM4', 9600)  
time.sleep(2)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

def eye_aspect_ratio(landmarks, eye_indices):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]
    def dist(a,b): return math.dist((a.x,a.y),(b.x,b.y))
    return (dist(p2,p6)+dist(p3,p5))/(2.0*dist(p1,p4))

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark
            left_EAR = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_EAR = eye_aspect_ratio(landmarks, RIGHT_EYE)
            avg_EAR = (left_EAR + right_EAR) / 2.0

            if avg_EAR < 0.22:   # Eyes closed
                cv2.putText(frame, "EYES CLOSED", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,0,255),2)
                arduino.write(b'0')
            else:   # Eyes open
                cv2.putText(frame, "EYES OPEN", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),2)
                arduino.write(b'1')

    cv2.imshow("Eye Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
