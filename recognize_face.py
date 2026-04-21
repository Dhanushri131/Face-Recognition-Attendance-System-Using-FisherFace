import cv2
import csv
import os
from datetime import datetime

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Load trained model
model = cv2.face.FisherFaceRecognizer_create()
model.read('trainer/trainer.yml')

# Load names from dataset folder in sorted order
names = {}
dataset_path = 'dataset'

folders = sorted(os.listdir(dataset_path))

id = 0
for subdir in folders:
    subject_path = os.path.join(dataset_path, subdir)

    if os.path.isdir(subject_path):
        names[id] = subdir
        id += 1

# Create attendance file if not exists
if not os.path.exists('attendance.csv'):
    with open('attendance.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Name', 'Date', 'Time'])

cap = cv2.VideoCapture(0)

# Store already marked names
marked_names = []

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture image")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = model.predict(face)

        if confidence < 500:
            name = names.get(label, 'Unknown')

            # Draw green box and name
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Mark attendance only once
            if name not in marked_names:
                marked_names.append(name)

                now = datetime.now()
                date = now.strftime('%Y-%m-%d')
                time = now.strftime('%H:%M:%S')

                with open('attendance.csv', 'a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([name, date, time])

                print(f"Attendance marked for {name}")

        else:
            # Draw red box for unknown person
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, 'Unknown', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Face Recognition Attendance System', frame)

    # Press Enter key to exit
    if cv2.waitKey(1) == 13:
        break

cap.release()
cv2.destroyAllWindows()
