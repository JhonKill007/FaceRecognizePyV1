import cv2
import os
import numpy as np

# Ruta de datos
dataPath = "./Data"
peopleList = os.listdir(dataPath)
print("Personas detectables:", peopleList)

labels = []
facesData = []
label = 0

# Recorremos cada carpeta de personas
for nameDir in peopleList:
    personPath = os.path.join(dataPath, nameDir)

    for fileName in os.listdir(personPath):
        filePath = os.path.join(personPath, fileName)
        img = cv2.imread(filePath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        facesData.append(img)
        labels.append(label)
    label += 1

# Entrenar el reconocedor LBPH
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
print("Entrenando modelo...")
face_recognizer.train(facesData, np.array(labels))

# Guardar modelo entrenado
face_recognizer.write("modelLBPHFace.xml")
print("Modelo LBPH entrenado y guardado como modelLBPHFace.xml")
