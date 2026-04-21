import cv2
import os

# Load Haar Cascade
face_classifier = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Enter person's name
name = input("Enter person name: ")
path = os.path.join('dataset', name)

# Create folder if it does not exist
if not os.path.exists(path):
    os.makedirs(path)

# Open webcam
cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture image")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        count += 1

        file_name = os.path.join(path, str(count) + '.jpg')
        cv2.imwrite(file_name, face)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Image {count}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('Collecting Face Images', frame)

    # Press Enter key or stop after 100 images
    if cv2.waitKey(1) == 13 or count == 100:
        break

cap.release()
cv2.destroyAllWindows()
print("Face samples collected successfully")
