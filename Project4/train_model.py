import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 10

TRAIN_DIR = "dataset/asl_alphabet_train/asl_alphabet_train"

datagen = ImageDataGenerator(
    rescale = 1./255,
    validation_split = 0.2
)

train_data = datagen.flow_from_directory(
    TRAIN_DIR,
    target_size = (IMG_SIZE, IMG_SIZE),
    batch_size = BATCH_SIZE,
    class_mode = "categorical",
    subset = "training"
)

val_data = datagen.flow_from_directory(
    TRAIN_DIR,
    target_size = (IMG_SIZE, IMG_SIZE),
    batch_size = BATCH_SIZE,
    class_mode = "categorical",
    subset = "validation"
)

model = Sequential([
    Conv2D(32, (3,3), activation = "relu", input_shape = (64,64,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation = "relu"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation = "relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation = "relu"),
    Dropout(0.5),
    Dense(29, activation = "softmax")
])

model.compile(
    optimizer = "adam",
    loss = "categorical_crossentropy",
    metrics = ["accuracy"]
)

model.fit(
    train_data,
    validation_data = val_data,
    epochs = EPOCHS
)

model.save("model/asl_model.h5")
print("Model trained and saved")