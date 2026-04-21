import cv2
import numpy as np
import os

# Dataset folder path
datasets = 'dataset'

# Create empty lists
images = []
labels = []
names = {}
id = 0

# Read all person folders inside dataset
for subdir in os.listdir(datasets):
    subject_path = os.path.join(datasets, subdir)

    # Check whether it is a folder
    if os.path.isdir(subject_path):
        names[id] = subdir

        # Read all images inside that folder
        for filename in os.listdir(subject_path):
            image_path = os.path.join(subject_path, filename)

            # Read image in grayscale
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            # Skip image if not loaded
            if image is None:
                continue

            # Resize all images to same size
            image = cv2.resize(image, (200, 200))

            # Add image and label
            images.append(image)
            labels.append(id)

        id += 1

# Convert labels to NumPy array
labels = np.array(labels)

# Check whether images are available
if len(images) == 0:
    print("No images found in dataset folder")
    exit()

print("Training model...")

# Create FisherFace recognizer
model = cv2.face.FisherFaceRecognizer_create()

# Train model
model.train(images, labels)

# Create trainer folder if not exists
if not os.path.exists('trainer'):
    os.makedirs('trainer')

# Save trained model
model.save('trainer/trainer.yml')

print("Model trained successfully")
print("trainer.yml file created successfully")
