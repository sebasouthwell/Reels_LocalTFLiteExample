from shared_variables import *
import tensorflow as tf

# Dataset Loading
training_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_FOLDER,
    validation_split=VALIDATION_SPLIT,
    subset="training",
    image_size=IMG_DIMENSIONS,
    batch_size=BATCH_SIZE,
    seed=SEED,
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_FOLDER,
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    image_size=IMG_DIMENSIONS,
    batch_size=BATCH_SIZE,
    seed=SEED,
)

class_names = training_dataset.class_names

# Model Creation

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255), # We turn the image pixels RGB into values between 0 and 1.
    tf.keras.layers.Conv2D(32, 3, activation='relu'), 
    tf.keras.layers.MaxPooling2D(), # Resizes the layer to be half, but works by taking max per quadrant, rather than average.
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(), 
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(class_names), activation='softmax') # We add a final activation layer, so rather than giving us pure tensor values, we can get probabilities per class, the softmax function just scales infinity to 0.1 with 0.5 being at 0.
])
# In the above model, we create a 3 layer convolutional neural network
# with 32, 64, and 64 filters respectively, where the output layer is
# 64 neurons.

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
# This model uses the Adam optimizer (which you can think of as a more
# adaptive/smooth version of Gradient Descent), the Sparse Categorical
# Crossentropy loss function (that focuses on distinct probabilities per
# class rather than a single loss value like in binary classification). 

model.fit(training_dataset, epochs=EPOCHS, validation_data=validation_dataset)

model_exporter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = model_exporter.convert()

with open(TFLITE_FILE_NAME, "wb") as f:
    f.write(tflite_model)

print(f"Model exported to {TFLITE_FILE_NAME}")

# Labels have to be exported also, as the model does not care about the names of the classes, it's just an index, that needs to be mapped to the actual class names. 

with open(LABELS_FILE_NAME, "w") as f:
    for label in class_names:
        f.write(f"{label}\n")

print(f"Labels exported to {LABELS_FILE_NAME}")
