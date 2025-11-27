import numpy as np
import tensorflow as tf
# tensorflow.keras imports (no need to redefine model architecture now)
from tensorflow.keras.models import load_model
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd # For better confusion matrix printing
import sys

# --- Configuration ---
# <<< --- YOU MUST SET THESE PATHS --- >>>
# Path to the directory containing 'test' folder with 5 classes
BASE_DATA_DIR = r"C:\mijolan\documents\MCA\mini project song classification\fer\data"
# Path to the NEWLY TRAINED 5-CLASS FULL MODEL file
MODEL_PATH = r"C:\mijolan\documents\MCA\mini project song classification\fer\full_model_5class.h5"
# <<< --- END OF REQUIRED PATHS --- >>>

TEST_DATA_DIR = os.path.join(BASE_DATA_DIR, 'test') # Should contain angry, calm, excited, happy, sad folders

# --- Model/Data Parameters ---
IMAGE_SIZE = (48, 48)
COLOR_MODE = 'grayscale'
EVAL_BATCH_SIZE = 64     # Match training batch size or adjust

# Define the 5 target classes in the order expected by the model/data loader
# (Usually alphabetical as inferred by image_dataset_from_directory)
# Using lowercase based on previous fixes
FINAL_5_CLASSES = ['Angry', 'Calm', 'Excited', 'Happy', 'Sad']
NUM_FINAL_CLASSES = len(FINAL_5_CLASSES)

# --- Helper Function for Preprocessing (Must match training) ---
def preprocess_image(image, label):
    """Applies the same rescaling used during training."""
    # Assuming training used rescale=1./255
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

# --- Main Script ---

# 1. Load the FULL 5-Class Trained Model
print(f"\nLoading 5-class model from {MODEL_PATH}...")
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file not found at {MODEL_PATH}")
    sys.exit(1)
try:
    # Load the entire model (architecture + weights + optimizer state)
    model_5_class = load_model(MODEL_PATH)
    print("5-class model loaded successfully.")

    # Optional: Verify the model structure, especially the output layer
    print("Model Summary:")
    model_5_class.summary()
    # Check output layer shape
    output_shape = model_5_class.output_shape
    if isinstance(output_shape, list): output_shape = output_shape[0] # Handle multi-output models if needed
    if output_shape[-1] != NUM_FINAL_CLASSES:
         print(f"\nWARNING: Loaded model output shape {output_shape} has {output_shape[-1]} neurons, but expected {NUM_FINAL_CLASSES}.")
         print("Ensure this is the correct 5-class model.\n")

except Exception as e:
    print(f"Error loading Keras model: {e}")
    sys.exit(1)


# 2. Load 5-Class Test Dataset
print(f"\nLoading 5-class test dataset from {TEST_DATA_DIR}...")
if not os.path.isdir(TEST_DATA_DIR):
    print(f"Error: Test data directory not found at {TEST_DATA_DIR}")
    sys.exit(1)
try:
    # Use image_dataset_from_directory
    test_dataset_5_class = tf.keras.utils.image_dataset_from_directory(
        TEST_DATA_DIR,
        labels='inferred',         # Infer labels from folder names
        label_mode='int',          # Get integer labels (0-4)
        image_size=IMAGE_SIZE,
        color_mode=COLOR_MODE,
        shuffle=False,             # DO NOT shuffle for evaluation
        batch_size=EVAL_BATCH_SIZE,
        interpolation='nearest'    # Use default or match training
    )

    # Verify class names match expectation
    inferred_class_names = test_dataset_5_class.class_names
    print(f"Classes inferred from test folders: {inferred_class_names}")
    if inferred_class_names != FINAL_5_CLASSES:
        print(f"Warning: Inferred class names {inferred_class_names} do not match expected order {FINAL_5_CLASSES}.")
        if set(inferred_class_names) != set(FINAL_5_CLASSES):
             print(f"Error: The folders found ({inferred_class_names}) do not contain the expected target classes ({FINAL_5_CLASSES}).")
             sys.exit(1)
        print("Using inferred order for reporting metrics.")
        report_class_labels = inferred_class_names
    else:
        print("Inferred class order matches target order.")
        report_class_labels = FINAL_5_CLASSES

    # Check number of classes matches
    if len(report_class_labels) != NUM_FINAL_CLASSES:
         print(f"Error: Expected {NUM_FINAL_CLASSES} classes, but found {len(report_class_labels)} folders/classes.")
         sys.exit(1)

    # Preprocess the dataset
    test_dataset_5_class = test_dataset_5_class.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_dataset_5_class = test_dataset_5_class.prefetch(buffer_size=tf.data.AUTOTUNE)

    num_test_samples = sum(1 for _ in tf.data.Dataset.unbatch(test_dataset_5_class))
    print(f"Found {num_test_samples} test samples belonging to the {NUM_FINAL_CLASSES} target classes.")

except Exception as e:
    print(f"Error loading dataset: {e}")
    sys.exit(1)


# 3. Make Predictions using the 5-Class Model
print("\nMaking predictions using the loaded 5-class model...")
try:
    # Predict using the 5-class model; output will have 5 probabilities per sample
    predictions_prob_5class = model_5_class.predict(test_dataset_5_class, verbose=1)
    # Get the index (0-4) of the highest probability
    pred_idx_5class = np.argmax(predictions_prob_5class, axis=1)
    print("Predictions complete.")
except Exception as e:
    print(f"Error during prediction: {e}")
    sys.exit(1)


# 4. Extract True Labels (0-4)
# No remapping needed now!
print("Extracting true labels (0-4 for the 5 classes)...")
y_true_5class = []
try:
    # Iterate through the test dataset to get the ground truth labels (0-4)
    for _, labels_batch in test_dataset_5_class:
        y_true_5class.extend(labels_batch.numpy())
    y_true_5class = np.array(y_true_5class)
    print(f"True labels extracted ({len(y_true_5class)}).")
except Exception as e:
    print(f"Error extracting true labels: {e}")
    sys.exit(1)

# Sanity check lengths
if len(y_true_5class) != len(pred_idx_5class):
    print(f"FATAL Error: Length mismatch after processing! True: {len(y_true_5class)}, Pred: {len(pred_idx_5class)}. Check data loading/processing.")
    sys.exit(1)
if len(y_true_5class) == 0:
    print("Error: No samples found to evaluate.")
    sys.exit(1)


# 5. Calculate Metrics on the 5 Classes
print("\nCalculating evaluation metrics for the 5 classes...")

# Labels relevant for the metrics (0 to NUM_FINAL_CLASSES-1)
valid_labels_for_metrics = np.arange(NUM_FINAL_CLASSES)

# Calculate metrics comparing true labels (0-4) and predicted labels (0-4)
accuracy = accuracy_score(y_true_5class, pred_idx_5class)

precision_macro = precision_score(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, average='macro', zero_division=0)
recall_macro = recall_score(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, average='macro', zero_division=0)
f1_macro = f1_score(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, average='macro', zero_division=0)

precision_weighted = precision_score(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, average='weighted', zero_division=0)
recall_weighted = recall_score(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, average='weighted', zero_division=0)
f1_weighted = f1_score(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, average='weighted', zero_division=0)

# Classification Report
report = classification_report(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics, target_names=report_class_labels, zero_division=0)

# Confusion Matrix
conf_matrix = confusion_matrix(y_true_5class, pred_idx_5class, labels=valid_labels_for_metrics)


# 6. Print Results
print("\n--- Evaluation: 5-Class Model ('full_model_5class.h5') ---") # Updated title
print(f"Model Path: {MODEL_PATH}")
print(f"Test Data Source: {TEST_DATA_DIR}")
print(f"Evaluated Classes: {report_class_labels} (Indices 0-{NUM_FINAL_CLASSES-1})")
print(f"Number of Samples Evaluated: {len(y_true_5class)}")
# Removed lines about remapping/ignored classes
print("-" * 60)
print(f"Overall Accuracy: {accuracy:.4f}") # Now reflects direct 5-class accuracy
print("-" * 60)
print(f"Metrics Calculated on the {NUM_FINAL_CLASSES} Classes:") # Simplified heading
print("Macro Averages (Equal weight per class):")
print(f"  Precision (Macro): {precision_macro:.4f}")
print(f"  Recall (Macro):    {recall_macro:.4f}")
print(f"  F1-score (Macro):  {f1_macro:.4f}")
print("-" * 40)
print("Weighted Averages (Weighted by class support):")
print(f"  Precision (Weighted): {precision_weighted:.4f}")
print(f"  Recall (Weighted):    {recall_weighted:.4f}")
print(f"  F1-score (Weighted):  {f1_weighted:.4f}")
print("-" * 60)
print(f"Classification Report ({NUM_FINAL_CLASSES} classes):") # Simplified heading
print(report)
print("-" * 60)
print(f"Confusion Matrix ({NUM_FINAL_CLASSES}x{NUM_FINAL_CLASSES} - Rows=True, Cols=Predicted):")
# Use pandas for nice formatting with labels
conf_matrix_df = pd.DataFrame(conf_matrix, index=report_class_labels, columns=report_class_labels)
print(conf_matrix_df)
print("-" * 60)


# 7. Plot Confusion Matrix
print("Plotting confusion matrix for the 5 classes...")
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=report_class_labels, yticklabels=report_class_labels)
plt.xlabel(f'Predicted Label ({NUM_FINAL_CLASSES} Classes)') # Simplified label
plt.ylabel(f'True Label ({NUM_FINAL_CLASSES} Classes)') # Simplified label
plt.title(f'Confusion Matrix: 5-Class Model Evaluation') # Updated title
plt.tight_layout()
# plt.savefig('confusion_matrix_5_class_eval.png') # Optional: save the plot
plt.show()

print("\nEvaluation finished.")