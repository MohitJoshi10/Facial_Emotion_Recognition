import cv2
import numpy as np
from keras.models import load_model
import json


model = load_model('model_file.h5')

with open('class_labels.json', 'r') as f:
    labels_dict = json.load(f)
labels_dict = {int(k): v for k, v in labels_dict.items()}  

faceDetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

image_path = "faces-small.jpg"
frame = cv2.imread(image_path)

if frame is None:
    print(f"Error: Unable to load image from {image_path}")
else:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = faceDetect.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        print("No faces detected in the image.")
    else:
        for x, y, w, h in faces:
            sub_face_img = gray[y:y+h, x:x+w]
            resized = cv2.resize(sub_face_img, (48, 48))
            normalized = resized / 255.0
            reshaped = np.reshape(normalized, (1, 48, 48, 1))

            result = model.predict(reshaped, verbose=0)
            label = np.argmax(result, axis=1)[0]

            color = (50, 50, 255)  
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(frame, (x, y - 40), (x + w, y), color, -1)
            cv2.putText(frame, labels_dict[label], (x + 10, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Emotion Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
