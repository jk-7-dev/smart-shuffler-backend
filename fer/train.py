# -*- coding: utf-8 -*-
"""
Created on Fri May  2 17:52:41 2025

@author: mijol
"""

import sys # Import sys for sys.exit
import tensorflow as tf
# Ensure compatibility if user has a specific TF version < 2.11
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
    # Use modern Adam if possible
    from tensorflow.keras.optimizers import Adam
    optimizer_kwargs = {'learning_rate': 0.0001, 'decay': 1e-6}
except ImportError:
    # Fallback for older TensorFlow where optimizers might be in legacy path
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
    from tensorflow.keras.optimizers.legacy import Adam
    optimizer_kwargs = {'lr': 0.0001, 'decay': 1e-6}
    print("Using tf.keras.optimizers.legacy.Adam")

from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os # Import os to potentially check paths later if needed

# --- Configuration ---

# <<< --- USER: Update these paths to your 5-class dataset --- >>>
train_dir = r"C:\mijolan\documents\MCA\mini project song classification\fer\data\train" # e.g., 'C:/mijolan/.../fer/data_5class/train'
val_dir = r"C:\mijolan\documents\MCA\mini project song classification\fer\data\test"  # e.g., 'C:/mijolan/.../fer/data_5class/test'
# <<< ------------------------------------------------------- >>>

# Check if paths exist (basic check)
if not os.path.isdir(train_dir):
    print(f"ERROR: Training directory not found at {train_dir}")
    sys.exit(1)
if not os.path.isdir(val_dir):
    print(f"ERROR: Validation directory not found at {val_dir}")
    sys.exit(1)

# <<< --- USER: Update these counts for your 5-class dataset --- >>>
# You need to count the total number of images in your train_dir and val_dir
# Example: Go into the 'train' folder, check properties, get 'Contains: X Files'
num_5class_train_samples = 20000  # Example: Replace with actual count in train_dir
num_5class_val_samples = 6043    # Example: Replace with actual count in val_dir
# <<< ---------------------------------------------------------- >>>

# --- Model/Data Parameters ---
img_width, img_height = 48, 48
batch_size = 64
epochs = 75     # Adjust if needed based on training performance
num_classes = 5 # MODIFIED: Now 5 classes

# --- Data Generators ---
# Same setup as before, generators will adapt to the data found in the directories
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

print(f"Setting up training generator from: {train_dir}")
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    color_mode="grayscale",
    class_mode='categorical', # Correct for categorical_crossentropy
    shuffle=True # Shuffle training data
)

print(f"Setting up validation generator from: {val_dir}")
val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    color_mode="grayscale",
    class_mode='categorical', # Correct for categorical_crossentropy
    shuffle=False # No need to shuffle validation data
)

# Verify class indices (optional but good practice)
print("Training class indices:", train_generator.class_indices)
print("Validation class indices:", val_generator.class_indices)
if train_generator.num_classes != num_classes:
     print(f"ERROR: Generator found {train_generator.num_classes} classes in {train_dir}, but expected {num_classes}.")
     sys.exit(1)
if val_generator.num_classes != num_classes:
     print(f"ERROR: Generator found {val_generator.num_classes} classes in {val_dir}, but expected {num_classes}.")
     sys.exit(1)

# --- Model Definition ---
print("Building 5-class model architecture...")
emotion_model = Sequential(name="Emotion_CNN_5_Class") # Renamed for clarity

emotion_model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(img_width, img_height, 1)))
emotion_model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Dropout(0.25))

emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
emotion_model.add(MaxPooling2D(pool_size=(2, 2)))
emotion_model.add(Dropout(0.25))

emotion_model.add(Flatten())
emotion_model.add(Dense(1024, activation='relu'))
emotion_model.add(Dropout(0.5))
# *** MODIFICATION: Final layer now has 5 neurons for 5 classes ***
emotion_model.add(Dense(num_classes, activation='softmax'))

print("Model Summary:")
emotion_model.summary()

# --- Compile Model ---
print("Compiling model...")
# Use the appropriate optimizer arguments based on TF version check above
optimizer = Adam(**optimizer_kwargs)

emotion_model.compile(loss='categorical_crossentropy',
                      optimizer=optimizer,
                      metrics=['accuracy'])

# --- Calculate Steps ---
# Ensure steps are at least 1, even if sample count is less than batch size
steps_per_epoch = max(1, num_5class_train_samples // batch_size)
validation_steps = max(1, num_5class_val_samples // batch_size)
print(f"Training steps per epoch: {steps_per_epoch}")
print(f"Validation steps per epoch: {validation_steps}")

# --- Train Model ---
print(f"\nStarting training for {epochs} epochs...")
# Use model.fit (preferred over deprecated fit_generator)
emotion_model_info = emotion_model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch, # Use calculated steps
    epochs=epochs,
    validation_data=val_generator,
    validation_steps=validation_steps # Use calculated steps
)

# --- Save Model ---
# Recommended: Save the full model (architecture + weights + optimizer state)
save_path_full = 'full_model_5class.h5' # MODIFIED Filename
print(f"\nSaving full trained model to {save_path_full}")
try:
    emotion_model.save(save_path_full)
    print("Model saved successfully.")
except Exception as e:
    print(f"Error saving full model: {e}")
    # Fallback: Save only weights if full model save fails
    save_path_weights = 'model_weights_5class.h5' # MODIFIED Filename
    print(f"Attempting to save weights only to {save_path_weights}")
    try:
        emotion_model.save_weights(save_path_weights)
        print("Weights saved successfully.")
    except Exception as e_w:
        print(f"Error saving weights: {e_w}")


print("\n--- Training Finished ---")

#--- Optional: Plot training history ---
import matplotlib.pyplot as plt

print("\nPlotting training history...")
try:
    acc = emotion_model_info.history['accuracy']
    val_acc = emotion_model_info.history['val_accuracy']
    loss = emotion_model_info.history['loss']
    val_loss = emotion_model_info.history['val_loss']

    epochs_range = range(1, len(acc) + 1) # Start range from 1 for plotting

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.tight_layout()
    plt.show()
    print("Plot displayed.")

except Exception as e:
    print(f"Could not plot history: {e}")