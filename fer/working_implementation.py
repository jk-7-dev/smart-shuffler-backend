
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image # Keras utility for image loading/processing
import sys # For sys.exit
import os # To check if files exist

# --- Configuration ---

# <<< --- USER: Update these paths --- >>>
# Path to your saved 5-class Keras model file (.h5 recommended)
MODEL_PATH = r"C:/Users/KC/OneDrive/Desktop/fer/full_model_5class.h5"
# Path to the single image you want to classify
IMAGE_PATH = "C:/Users/KC/OneDrive/画像/Camera Roll/WIN_20250505_11_17_14_Pro.jpg"
# <<< ---------------------------- >>>

# --- Model/Data Parameters ---
IMG_WIDTH, IMG_HEIGHT = 48, 48 # Should match training dimensions
# IMPORTANT: Ensure this order matches the training output (usually alphabetical folders: angry, calm, excited, happy, sad)
CLASS_LABELS = ['Angry', 'Calm', 'Excited', 'Happy', 'Sad']
NUM_CLASSES = len(CLASS_LABELS) # Should be 5

# --- 1. Load the Trained Model ---
print(f"Loading model from {MODEL_PATH}...")
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model file not found at {MODEL_PATH}")
    sys.exit(1)

try:
    # Load the entire model (architecture + weights + optimizer state)
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")

    # Sanity check the output layer
    try:
         output_shape = model.output_shape
         if isinstance(output_shape, list): # Handle models with multiple outputs if necessary
             output_shape = output_shape[0]
         if output_shape[-1] != NUM_CLASSES:
             print(f"Warning: Loaded model's output layer has {output_shape[-1]} neurons, but expected {NUM_CLASSES}.")
             print("Ensure you loaded the correct 5-class model.")
             # Optionally exit if this is critical: sys.exit(1)
    except Exception as e_shape:
        print(f"Could not automatically determine model output shape: {e_shape}")


# --- Uncomment this block ONLY if you saved ONLY weights (.h5) and not the full model ---
# --- and comment out the tf.keras.models.load_model(MODEL_PATH) line above ---
#
#    print("Attempting to load architecture and weights separately...")
#    # --- Re-define the EXACT SAME 5-class architecture here ---
#    from tensorflow.keras.models import Sequential
#    from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
#    # --- Start Copied Architecture ---
#    model = Sequential(name="Emotion_CNN_5_Class") # Same name helps
#    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 1)))
#    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
#    model.add(MaxPooling2D(pool_size=(2, 2)))
#    model.add(Dropout(0.25))
#    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
#    model.add(MaxPooling2D(pool_size=(2, 2)))
#    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
#    model.add(MaxPooling2D(pool_size=(2, 2)))
#    model.add(Dropout(0.25))
#    model.add(Flatten())
#    model.add(Dense(1024, activation='relu'))
#    model.add(Dropout(0.5))
#    model.add(Dense(NUM_CLASSES, activation='softmax')) # Ensure NUM_CLASSES is 5
#    # --- End Copied Architecture ---
#    print("Architecture defined. Loading weights...")
#    # Update path if your weights file has a different name
#    model.load_weights('model_weights_5class.h5')
#    print("Weights loaded successfully.")
#
# --- End of weights loading block ---

except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)


# --- 2. Load and Preprocess the Single Image ---
print(f"Loading and preprocessing image from {IMAGE_PATH}...")
if not os.path.exists(IMAGE_PATH):
    print(f"ERROR: Image file not found at {IMAGE_PATH}")
    sys.exit(1)

try:
    # Load image in grayscale, resizing to target dimensions (48x48)
    img = image.load_img(IMAGE_PATH,
                         target_size=(IMG_WIDTH, IMG_HEIGHT),
                         color_mode="grayscale") # Ensure grayscale

    # Convert image to numpy array -> shape (48, 48, 1)
    img_array = image.img_to_array(img)

    # --- Apply the SAME preprocessing as during training ---
    # Rescale pixel values from [0, 255] to [0, 1]
    img_array = img_array / 255.0

    # Add batch dimension: model expects input shape (batch_size, height, width, channels)
    # Shape becomes (1, 48, 48, 1)
    img_batch = np.expand_dims(img_array, axis=0)

    print(f"Image preprocessed successfully. Input shape for model: {img_batch.shape}")

except Exception as e:
    print(f"Error loading/processing image: {e}")
    sys.exit(1)


# --- 3. Make Prediction ---
print("Making prediction...")
try:
    predictions = model.predict(img_batch)
    # predictions is an array of probabilities for each class, shape (1, 5)
    # e.g., [[0.1, 0.05, 0.7, 0.1, 0.05]]

    print(f"Raw prediction output (probabilities): {predictions}")

    # Get the index of the class with the highest probability
    predicted_index = np.argmax(predictions[0])

    # Get the confidence score (probability) for the predicted class
    confidence = np.max(predictions[0]) # Or predictions[0][predicted_index]

except Exception as e:
    print(f"Error during prediction: {e}")
    sys.exit(1)


# --- 4. Map Index to Class Label ---
try:
    # Use the index to get the corresponding label from our list
    predicted_class_label = CLASS_LABELS[predicted_index]
except IndexError:
    print(f"Error: Predicted index {predicted_index} is out of bounds for CLASS_LABELS list (length {len(CLASS_LABELS)}).")
    print("Check if CLASS_LABELS order matches the model's training output.")
    sys.exit(1)

# --- 5. Display Result ---
print("\n--- Prediction Result ---")
print(f"Image Path          : {IMAGE_PATH}")
print(f"Predicted Class Index: {predicted_index}")
print(f"Predicted Class Name : {predicted_class_label}")
print(f"Confidence Score    : {confidence:.4f}") # Format to 4 decimal places

# Optional: Display probabilities for all classes
print("\nProbabilities per class:")
for i, label in enumerate(CLASS_LABELS):
    print(f"  - {label:<10}: {predictions[0][i]:.4f}") # Pad label for alignment