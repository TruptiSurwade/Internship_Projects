import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model/asl_model.h5")

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE", "NOTHING"]

img_path = "dataset/asl_alphabet_test/asl_alphabet_test/A_test.jpg"

img = cv2.imread(img_path)
img = cv2.resize(img, (64,64))
img = img / 255.0
img = np.reshape(img, (1,64, 64, 3))

prediction = model.predict(img)
print("Predicted Letter:", labels[np.argmax(prediction)])