# Required imports (combine from both scripts)
from flask import Flask, request, jsonify
from flask_cors import CORS, cross_origin
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
# No splitting needed for inference
from transformers import AutoTokenizer, AutoModel # NOW REQUIRED
import joblib # For loading sklearn objects
import warnings
import sys
import io
import os
import math
import uuid
import logging

# Ignore specific warnings
warnings.filterwarnings("ignore", category=UserWarning, message="Precision is ill-defined")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, message="The verbose parameter is deprecated")

# === Configuration ===
# --- Paths ---
# !! IMPORTANT: Set the path to your MASTER file containing all features/lyrics !!
MASTER_FEATURES_CSV_PATH = r"C:\Users\KC\OneDrive\Desktop\New folder\Split_model\models\features_output_ver1_FINAL.csv" # <--- VERIFY THIS PATH matches your CSV location

# Paths to the SAVED Artifacts from training
ARTIFACT_DIR = r"C:\Users\KC\OneDrive\Desktop\New folder\Split_model\models" # Directory containing saved artifacts
AUDIO_MODEL_PATH = os.path.join(ARTIFACT_DIR, 'best_ffnn_model_audio_withTempo.pth')
TEXT_MODEL_PATH = os.path.join(ARTIFACT_DIR, 'best_ffnn_model_text_indicbert.pth')
AUDIO_SCALER_PATH = os.path.join(ARTIFACT_DIR, 'scaler_audio.joblib')
TEXT_SCALER_PATH = os.path.join(ARTIFACT_DIR, 'scaler_text.joblib')
LABEL_ENCODER_PATH = os.path.join(ARTIFACT_DIR, 'label_encoder.joblib')
AUDIO_FEATURES_PATH = os.path.join(ARTIFACT_DIR, 'audio_feature_names.joblib') # MUST contain the correct audio column names from your CSV
TEXT_ZERO_VAR_INDICES_PATH = os.path.join(ARTIFACT_DIR, 'text_zero_var_indices.joblib')

# Text Transformer Model (MUST match the one used for training TEXT_MODEL_PATH)
TEXT_TRANSFORMER_MODEL = "ai4bharat/IndicBERTv2-mlm-only" # Make sure this matches training!

# --- Parameters ---
MAX_LEN = 128 # Max sequence length for transformer tokenizer
BATCH_SIZE_PREDICT = 64 # Batch size for prediction (mainly affects embedding generation if done in batches)
DROPOUT_RATE = 0.3 # Needed to define FFNN architecture correctly

# Fusion Weights
ANGRY_TEXT_WEIGHT = 0.0
ANGRY_AUDIO_WEIGHT = 1.0

# --- Column Names (Updated based on your provided list) ---
MASTER_URI_COLUMN = 'track_uri'         # Column name in your MASTER CSV to match against
MASTER_NAME_COLUMN = 'Track Name'       # Column name for track name in your MASTER CSV
MASTER_LYRICS_COLUMN = 'Lyrics'         # Column name for lyrics in your MASTER CSV (NOW REQUIRED)
# BERT_PREFIX = 'bert_'                 # No longer needed as we generate embeddings

# --- Device Setup ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Function to check for NaNs/Infs ===
def check_array_validity(arr, name):
    """Checks for NaNs/Infs in numpy arrays and imputes with 0. Handles object types."""
    if arr is None: return arr
    if isinstance(arr, torch.Tensor): arr = arr.cpu().numpy()

    if arr.dtype == 'object':
        original_shape = arr.shape
        arr = pd.to_numeric(arr.flatten(), errors='coerce').reshape(original_shape)

    if np.isnan(arr).any() or np.isinf(arr).any():
        logging.warning(f"NaN or Inf found in array '{name}'! Imputing with 0.")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # else: logging.debug(f"Array '{name}' verified.")
    return arr

# === Define Simplified FFNN Model ===
class FFNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(FFNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# === Helper Function for Tempo Parsing ===
def parse_tempo(x):
    """Safely parses tempo values, potentially stored as strings like '[120.0]'."""
    val_str = str(x).strip()
    if isinstance(x, (int, float)):
        return x
    if val_str.startswith('[') and val_str.endswith(']'):
        val_str = val_str[1:-1]
    return pd.to_numeric(val_str, errors='coerce')

# === Flask App Initialization ===
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://localhost:8888"}}) # Adjust origin if needed
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# === Load Artifacts Globally (Load Once) ===
logging.info("Loading models and preprocessing objects...")
try:
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    scaler_audio = joblib.load(AUDIO_SCALER_PATH)
    scaler_text = joblib.load(TEXT_SCALER_PATH)
    expected_audio_features = joblib.load(AUDIO_FEATURES_PATH) # CRITICAL: This list MUST match the column names in your master CSV
    text_zero_var_indices = joblib.load(TEXT_ZERO_VAR_INDICES_PATH)

    num_classes = len(label_encoder.classes_)
    num_audio_features = len(expected_audio_features)

    # --- Load Text Transformer and Determine Text Feature Dimension ---
    # Now loading the transformer as we will generate embeddings
    tokenizer_text = AutoTokenizer.from_pretrained(TEXT_TRANSFORMER_MODEL)
    model_text_transformer = AutoModel.from_pretrained(TEXT_TRANSFORMER_MODEL).to(DEVICE)
    model_text_transformer.eval() # Set to evaluation mode
    hidden_size = model_text_transformer.config.hidden_size # Get dimension from loaded model config
    num_text_features = hidden_size - len(text_zero_var_indices) # Dim after removing zero variance
    logging.info(f"Configured to generate text embeddings. Transformer Dim: {hidden_size}, Final Dim after ZV removal: {num_text_features}")
    # --- End Text Transformer Loading ---

    # Load Models
    model_audio = FFNN(num_audio_features, num_classes).to(DEVICE)
    model_text = FFNN(num_text_features, num_classes).to(DEVICE) # Use calculated num_text_features

    model_audio.load_state_dict(torch.load(AUDIO_MODEL_PATH, map_location=DEVICE))
    model_text.load_state_dict(torch.load(TEXT_MODEL_PATH, map_location=DEVICE))

    model_audio.eval()
    model_text.eval()

    # Get Angry Index for fusion logic
    angry_index = list(label_encoder.classes_).index('Angry') # Ensure 'Angry' is in your classes

    logging.info(f"Loaded LabelEncoder. Classes: {label_encoder.classes_}")
    logging.info(f"Loaded Audio Scaler.")
    logging.info(f"Loaded Text Scaler.")
    logging.info(f"Expected audio features ({num_audio_features}). Ensure these match columns in the master CSV!") # Added emphasis
    logging.info(f"Loaded text zero-variance indices to remove ({len(text_zero_var_indices)}).")
    logging.info("Loaded trained FFNN models.")
    logging.info(f"Loaded Text Transformer base model: {TEXT_TRANSFORMER_MODEL}")
    logging.info(f"Index for 'Angry': {angry_index}")
    logging.info(f"Using device: {DEVICE}")

except FileNotFoundError as e:
    logging.error(f"Failed to load artifact: {e}. Ensure all .joblib, .pth files, and transformer model '{TEXT_TRANSFORMER_MODEL}' are accessible and paths are correct in {ARTIFACT_DIR}.")
    sys.exit(1)
except ValueError as e:
    logging.error(f"Configuration error during loading: {e}")
    sys.exit(1)
except ImportError as e:
    logging.error(f"Import error: {e}. Did you install 'transformers' library? (`pip install transformers`)")
    sys.exit(1)
except Exception as e:
    logging.error(f"Failed loading artifacts: {e}", exc_info=True)
    sys.exit(1)


# === Load Master Data (Consider pre-loading if static and fits memory) ===
logging.info(f"Loading MASTER feature data file: {MASTER_FEATURES_CSV_PATH}")
try:
    if not os.path.exists(MASTER_FEATURES_CSV_PATH):
        raise FileNotFoundError(f"Master feature CSV file not found: {MASTER_FEATURES_CSV_PATH}")

    try:
        master_df_full = pd.read_csv(MASTER_FEATURES_CSV_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        logging.warning("UTF-8 decoding failed, trying cp1252...")
        master_df_full = pd.read_csv(MASTER_FEATURES_CSV_PATH, encoding='cp1252')

    logging.info(f"Master features loaded successfully. Shape: {master_df_full.shape}")

    # Check for essential columns in master (Updated to include Lyrics)
    master_essential = [MASTER_URI_COLUMN, MASTER_NAME_COLUMN, MASTER_LYRICS_COLUMN] + expected_audio_features

    missing_master_cols = [col for col in master_essential if col not in master_df_full.columns]
    if missing_master_cols:
        # Check if the issue is just the audio features list vs the actual columns
        actual_cols = set(master_df_full.columns)
        expected_audio_set = set(expected_audio_features)
        missing_audio_specific = list(expected_audio_set - actual_cols)
        if missing_audio_specific:
             logging.error(f"Master Feature CSV is missing specific audio columns defined in '{AUDIO_FEATURES_PATH}': {missing_audio_specific}. Other missing: {list(set(missing_master_cols) - expected_audio_set)}")
        else:
             logging.error(f"Master Feature CSV is missing required columns: {missing_master_cols}. Check column names.")
        sys.exit(1)

    # Optional: Clean URI column in master data once on load
    master_df_full[MASTER_URI_COLUMN] = master_df_full[MASTER_URI_COLUMN].str.strip()

except FileNotFoundError as e:
    logging.error(f"{e}")
    sys.exit(1)
except ValueError as e:
    logging.error(f"Data validation error in master CSV: {e}")
    sys.exit(1)
except Exception as e:
    logging.error(f"Error loading master feature data: {e}", exc_info=True)
    sys.exit(1)


# === Text Embedding Generation Function (NOW USED) ===
def get_lyrics_embedding_predict(text):
    """Generates text embedding using the loaded transformer."""
    with torch.no_grad():
        inputs = tokenizer_text(str(text), return_tensors="pt", truncation=True, padding='max_length', max_length=MAX_LEN).to(DEVICE)
        outputs = model_text_transformer(**inputs)
        # Mean pooling (consistent with first script)
        attention_mask = inputs['attention_mask']
        mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9) # Prevent division by zero for empty sequences
        embedding = (sum_embeddings / sum_mask).squeeze().cpu().numpy()

        # Check for NaNs/Infs in the generated embedding itself
        if np.isnan(embedding).any() or np.isinf(embedding).any():
            logging.warning(f"NaN/Inf detected in generated embedding for text snippet starting with '{str(text)[:50]}...'. Returning zeros.")
            return np.zeros(hidden_size) # Use the globally known hidden_size
        return embedding


# === API Endpoint ===
@app.route('/shuffle', methods=['POST'])
@cross_origin(origin='http://localhost:8888') # Adjust origin if needed
def predict_tracks_moods():
    """
    API endpoint to predict moods for a list of track IDs.
    Expects JSON: {"track_ids": ["id1", "id2", ...], "mood": "OptionalMoodFilter"}
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body must be JSON."}), 400

        input_track_ids = data.get('track_ids', [])
        mood_filter = data.get('mood', None)

        if not isinstance(input_track_ids, list) or not input_track_ids:
            return jsonify({"error": "'track_ids' must be a non-empty list."}), 400
        if mood_filter and not isinstance(mood_filter, str):
            return jsonify({"error": "'mood' must be a string if provided."}), 400
        if mood_filter and mood_filter not in label_encoder.classes_:
             return jsonify({"error": f"Invalid 'mood'. Available moods: {list(label_encoder.classes_)}"}), 400

        # Log the received mood filter
        logging.info(f"Received mood filter: {mood_filter}")

        # --- 1. Convert Track IDs to URIs and Match ---
        input_uris = [f"spotify:track:{track_id.strip()}" for track_id in input_track_ids]
        logging.info(f"Received {len(input_uris)} URIs for prediction.")

        matched_mask = master_df_full[MASTER_URI_COLUMN].isin(input_uris)
        df_matched = master_df_full[matched_mask].copy()

        matched_uris = set(df_matched[MASTER_URI_COLUMN])
        unmatched_uris = [uri for uri in input_uris if uri not in matched_uris]

        logging.info(f"Found {len(df_matched)} matches out of {len(input_uris)} input URIs.")
        if unmatched_uris:
            logging.warning(f"Could not find features for {len(unmatched_uris)} URIs: {unmatched_uris[:5]}{'...' if len(unmatched_uris)>5 else ''}")

        if df_matched.empty:
            return jsonify({"error": "No matching tracks found in the master dataset for the provided IDs."}), 404

        # --- 2. Preprocess Matched Data ---
        logging.info("Preprocessing matched data...")

        #   --- 2a. Process Audio Features ---
        # Select audio features based on the list loaded from joblib
        audio_features_df = df_matched[expected_audio_features].copy()

        if 'tempo' in expected_audio_features:
            try:
                audio_features_df['tempo'] = audio_features_df['tempo'].apply(parse_tempo)
                if audio_features_df['tempo'].isnull().any():
                     logging.warning("NaNs found in 'tempo' column after parsing. Will be imputed.")
            except Exception as e:
                logging.warning(f"Tempo parsing failed on matched data: {e}. Tempo column might contain NaNs.")

        for col in expected_audio_features:
            audio_features_df[col] = pd.to_numeric(audio_features_df[col], errors='coerce')

        nan_counts_audio = audio_features_df.isna().sum().sum()
        if nan_counts_audio > 0:
            logging.warning(f"Found {nan_counts_audio} NaN values in matched audio data before imputation. Filling with 0.")
            audio_features_df = audio_features_df.fillna(0)

        X_audio_processed = audio_features_df.values
        X_audio_processed = check_array_validity(X_audio_processed, "X_audio_processed")

        X_audio_scaled = scaler_audio.transform(X_audio_processed)
        X_audio_scaled = check_array_validity(X_audio_scaled, "X_audio_scaled")

        X_audio_tensor = torch.tensor(X_audio_scaled, dtype=torch.float32).to(DEVICE)


        #   --- 2b. Process Text Features (Generating Embeddings from Lyrics) ---
        logging.info("Generating text embeddings for matched data using 'Lyrics' column...")
        if MASTER_LYRICS_COLUMN not in df_matched.columns:
            logging.error(f"Cannot generate embeddings: Matched data is missing the lyrics column '{MASTER_LYRICS_COLUMN}'.")
            return jsonify({"error": f"Missing '{MASTER_LYRICS_COLUMN}' column needed for text processing."}), 500

        # Handle missing lyrics before generating embeddings
        df_matched[MASTER_LYRICS_COLUMN] = df_matched[MASTER_LYRICS_COLUMN].fillna('')
        lyrics_embeddings_list = []

        # Process lyrics one by one to generate embeddings
        for i, lyrics in enumerate(df_matched[MASTER_LYRICS_COLUMN]):
            try:
                # Call the embedding function defined above
                embedding = get_lyrics_embedding_predict(lyrics)
                lyrics_embeddings_list.append(embedding)
            except Exception as e:
                # Log error and append zeros if embedding fails for a track
                logging.warning(f"Embedding generation failed for track index {i} (URI: {df_matched.iloc[i][MASTER_URI_COLUMN]}): {e}. Using zeros.")
                lyrics_embeddings_list.append(np.zeros(hidden_size)) # Use global hidden_size

        # Combine embeddings into a NumPy array
        X_text_embeddings_np = np.array(lyrics_embeddings_list)
        # Check validity after generation (important if get_lyrics_embedding_predict can return NaNs/Infs despite internal check)
        X_text_embeddings_np = check_array_validity(X_text_embeddings_np, "X_text_embeddings_generated")

        # Apply zero-variance removal using loaded indices
        if len(text_zero_var_indices) > 0:
            # Ensure indices are valid for the current embedding dimension
            valid_zv_indices = [idx for idx in text_zero_var_indices if idx < X_text_embeddings_np.shape[1]]
            if len(valid_zv_indices) != len(text_zero_var_indices):
                logging.warning(f"Some text zero-variance indices were out of bounds for the {X_text_embeddings_np.shape[1]} embedding dimension. Using only valid indices.")
            if valid_zv_indices: # Only delete if there are valid indices
                 X_text_embeddings_np = np.delete(X_text_embeddings_np, valid_zv_indices, axis=1)

        X_text_processed = check_array_validity(X_text_embeddings_np, "X_text_processed_zv") # Check after ZV removal

        # --- End Text Processing ---


        # Scale text features (after potential ZV removal)
        if X_text_processed.shape[1] != num_text_features:
             # This error check is crucial
             logging.error(f"Mismatch in text feature dimensions after preprocessing! Expected {num_text_features}, got {X_text_processed.shape[1]}. Check ZV indices, transformer model, or embedding generation.")
             return jsonify({"error": "Internal error in text feature dimension handling."}), 500

        X_text_scaled = scaler_text.transform(X_text_processed)
        X_text_scaled = check_array_validity(X_text_scaled, "X_text_scaled") # Check after scaling

        X_text_tensor = torch.tensor(X_text_scaled, dtype=torch.float32).to(DEVICE)


        # --- 3. Predict using Fusion Logic ---
        logging.info("Applying fusion prediction...")
        predictions = []

        with torch.no_grad():
            batch_audio = X_audio_tensor
            batch_text = X_text_tensor

            audio_logits = model_audio(batch_audio)
            text_logits = model_text(batch_text)

            audio_probs = F.softmax(audio_logits, dim=1).cpu().numpy()
            text_probs = F.softmax(text_logits, dim=1).cpu().numpy()

            fused_probs_batch = np.zeros_like(audio_probs)
            for i in range(audio_probs.shape[0]):
                fused_probs_batch[i, angry_index] = (ANGRY_TEXT_WEIGHT * text_probs[i, angry_index]) + \
                                                    (ANGRY_AUDIO_WEIGHT * audio_probs[i, angry_index])
                for c_idx in range(num_classes):
                    if c_idx != angry_index:
                        fused_probs_batch[i, c_idx] = audio_probs[i, c_idx]

            final_pred_indices_batch = np.argmax(fused_probs_batch, axis=1)
            predictions.extend(final_pred_indices_batch.tolist())

        predicted_class_indices = np.array(predictions)
        predicted_class_names = label_encoder.inverse_transform(predicted_class_indices)

        # --- 4. Format Output ---
        logging.info("Formatting results...")

        df_matched['predicted_mood'] = predicted_class_names

        output = {}
        result_groups = df_matched.groupby('predicted_mood')

        for mood, group_df in result_groups:
            # Use MASTER_NAME_COLUMN ('Track Name') and MASTER_URI_COLUMN ('track_uri')
            tracks_data = group_df[[MASTER_URI_COLUMN, MASTER_NAME_COLUMN]].to_dict(orient='records')
            for track_dict in tracks_data:
                 track_dict['track_id'] = track_dict[MASTER_URI_COLUMN].split(':')[-1]
                 # Optionally rename columns for the final JSON output if desired
                 # track_dict['uri'] = track_dict.pop(MASTER_URI_COLUMN)
                 # track_dict['name'] = track_dict.pop(MASTER_NAME_COLUMN)

            output[mood] = tracks_data

        if mood_filter:
            filtered_output = {mood_filter: output.get(mood_filter, [])}
            output = filtered_output

        response_payload = {
            "mood_predictions": output,
            "unmatched_track_uris": unmatched_uris
        }
        logging.info(f"Final output: {response_payload}")
        logging.info("Mood prediction successful.")
        return jsonify(response_payload), 200

    except MemoryError:
         logging.error("MemoryError occurred, potentially during embedding generation or large data processing.")
         return jsonify({"error": "Insufficient memory to process the request."}), 507
    except Exception as e:
        logging.error(f"Error during prediction for request {request.get_data()}: {str(e)}", exc_info=True)
        return jsonify({"error": "An unexpected error occurred during prediction."}), 500


# === Run Flask App ===
if __name__ == '__main__':
    # Consider adding host='0.0.0.0' if you need access from other devices on your network
    app.run(port=5000, debug=False) # Use debug=False for production/stable testing