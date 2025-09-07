import cv2
import os
import numpy as np
from collections import deque

dataPath = "./Data"
imagePaths = os.listdir(dataPath)
print('Personas detectables:', imagePaths)

pred_history = deque(maxlen=20)


face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read("modelLBPHFace.xml")


face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

def detect_faces_dnn(frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()
    faces = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.7:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return faces


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces_dnn(frame)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        rostro = gray[y:y+h, x:x+w]
        if rostro.size == 0:
            continue
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)

        label, confidence = face_recognizer.predict(rostro)
        # print(f"Label: {label}, Confianza: {confidence}")

        if confidence < 6000:
            pred_history.append(imagePaths[label])
        else:
            pred_history.append("Desconocido")

        final_label = max(set(pred_history), key=pred_history.count)
        color = (0, 255, 0) if final_label != "Desconocido" else (0, 0, 255)
        cv2.putText(frame, final_label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    cv2.imshow('Reconocimiento Facial', frame)

    k = cv2.waitKey(1)
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()
