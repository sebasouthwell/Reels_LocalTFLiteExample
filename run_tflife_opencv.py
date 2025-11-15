from shared_variables import TFLITE_FILE_NAME, LABELS_FILE_NAME, DEBUG
import cv2
import numpy as np
import tensorflow as tf

with open(LABELS_FILE_NAME, "r") as f:
    labels = f.readlines()

tflife_model = tf.lite.Interpreter(model_path=TFLITE_FILE_NAME)
tflife_model.allocate_tensors() # This just allocates the memory for the model.

input_details = tflife_model.get_input_details() # This gets the input details (aka the shape of the input tensor/first layer of the model)
output_details = tflife_model.get_output_details() # This gets the output details (aka the shape of the output tensor/last layer of the model)

# This bit isn't needed but, it allows to know on start, what the shape of the input and output tensors are.
if (True):
    input_shape = input_details[0]['shape'] 
    output_shape = output_details[0]['shape']
    print(f"Input shape: {input_shape}")
    print(f"Output shape: {output_shape}")
    print(f"Labels: {labels}")

# This just sets up the camera, for OpenCV to use live later.
camera = cv2.VideoCapture(0)

def predict_image(image) -> (str, float):
    img_data = image.astype(np.float32) # We don't need to divide the image pixel values by 255.0, as the model has a Rescaling layer that will normalize the image to 0-1.
    img_data = np.expand_dims(img_data, axis=0) # We increase the amount of dimensions by 1, effectively adding surrounding brackets around this 3D array, so it becomes a 4D array. Original format was (image_height, image_width, 3 (RGB)), now it's (1, image_height, image_width, 3 (RGB)), which allows us to see probabilities per class in the additional dimension.
    tflife_model.set_tensor(input_details[0]['index'], img_data) # We set the first layer of our neural network to the image data.
    tflife_model.invoke() # We run the model, this operation isn't that bad, as we have already trained it, so we are just running our CNN.
    probabilities = tflife_model.get_tensor(output_details[0]['index'])[0] # Model outputs probabilities directly (0-1 range, sum to 1)
    print(f"Probabilities: {probabilities}")
    highest_probability_index = np.argmax(probabilities) # We find the index of the highest probability.

    return (labels[highest_probability_index].strip(),
            probabilities[highest_probability_index])


while True: 
    returned_value, frame = camera.read()
    if not returned_value:
        break # We can't read the camera, so we break the loop.
    # We resize the frame to the input shape of the model, and the expected image dimensions.
    resized_frame = cv2.resize(frame, (input_shape[1], input_shape[2]))
    rgb_image = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    predicted_class, probability = predict_image(rgb_image)
    if (probability > 0.5):
        cv2.putText(frame, f"{predicted_class} ({probability:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live Classifier", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()