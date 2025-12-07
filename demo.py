import cv2
import time
import os
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
from sklearn.neural_network import MLPClassifier # Included for completeness in final script

# --- Configuration & Global Variables ---
MODELS_DIR = "./models/"
PREPROCESS_DIR = "./preprocessing/" 

CLASS_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'] 
DEMO_FEATURE_LIST = ['hog', 'regional'] # Assumed combined feature list

# --- Feature Extraction Functions (MUST match those used in training) ---

def extract_hog_features(X):
    """Extract HOG features"""
    hog_features = []
    for img in X:
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)
        features = hog(img, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), visualize=False, block_norm='L2-Hys')
        hog_features.append(features)
    return np.array(hog_features)

def extract_lbp_features(X, radius=3, n_points=24):
    """Extract LBP features"""
    lbp_features = []
    for img in X:
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)
        lbp = local_binary_pattern(img, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, 
                             range=(0, n_points + 2), density=True)
        lbp_features.append(hist)
    return np.array(lbp_features)

def extract_regional_features(X):
    """Extract features from facial regions"""
    regional_features = []
    for img in X:
        features = []
        # Define regions (assuming 48x48 input image)
        regions = {
            'eyes': img[8:20, 8:40],
            'mouth': img[28:42, 12:36],
            'forehead': img[2:12, 12:36],
            'left_cheek': img[18:32, 4:16],
            'right_cheek': img[18:32, 32:44],
            'nose': img[20:30, 20:28]
        }
        for region in regions.values():
            features.extend([np.mean(region), np.std(region), 
                              np.min(region), np.max(region)])
        regional_features.append(features)
    return np.array(regional_features)

def extract_gradient_features(X):
    """Extract gradient-based features"""
    gradient_features = []
    for img in X:
        if img.dtype != np.uint8:
            img_8bit = (img * 255).astype(np.uint8)
        else:
             img_8bit = img
        grad_x = cv2.Sobel(img_8bit, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img_8bit, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features = [
            np.mean(magnitude), np.std(magnitude),
            np.max(magnitude), np.min(magnitude),
        ]
        # Re-adding placeholders to match the expected feature count if needed
        features.extend([0.0, 0.0])
        gradient_features.append(features)
    return np.array(gradient_features)


def extract_combined_features(X, feature_types):
    """Combine multiple feature types for the full dataset or a single image."""
    combined = []
    
    for feature_type in feature_types:
        if feature_type == 'hog':
            features = extract_hog_features(X)
        elif feature_type == 'lbp':
            features = extract_lbp_features(X)
        elif feature_type == 'regional':
            features = extract_regional_features(X)
        elif feature_type == 'gradients':
            features = extract_gradient_features(X)
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
        combined.append(features)
    
    if len(combined) == 1:
        return combined[0]
    
    return np.hstack(combined)

# --- Artifact Loading Function (MLP ONLY) ---

def load_mlp_artifacts():
    """Loads only the artifacts required for the MLP model."""
    artifacts = {}
    
    try:
        # 1. Load the SCALER (from preprocessing folder)
        with open(os.path.join(PREPROCESS_DIR, "scaler.pkl"), 'rb') as f:
            artifacts['scaler'] = pickle.load(f)
            
        # 2. Load the MLP MODEL (from models folder)
        with open(os.path.join(MODELS_DIR, "mlp_model.pkl"), 'rb') as f:
            artifacts['mlp_model'] = pickle.load(f)
            
        # 3. Hardcode the list artifacts (for use in prediction)
        artifacts['feature_list'] = DEMO_FEATURE_LIST
        
        print(f"✓ Successfully loaded MLP model and Scaler from respective directories.")
        return artifacts
        
    except FileNotFoundError as e:
        print(f"\n❌ FATAL ERROR: Cannot run demo. Missing component: {e}")
        return None

# --- Core Prediction Function (MLP ONLY) ---

def predict_mlp_emotion(face_image_48x48, artifacts):
    """Processes the image and predicts the emotion using the MLP model."""
    
    scaler = artifacts['scaler']
    mlp_model = artifacts['mlp_model']
    feature_list = artifacts['feature_list']
    
    # 1. UNIVERSAL DATA PREP (Extract and Scale)
    raw_features = extract_combined_features([face_image_48x48], feature_list) 
    
    # Apply the SAVED SCALER to standardize the features
    Xq_scaled = scaler.transform(raw_features) 
    
    # Reshape for the model (MLP takes a 2D array [1, 926])
    Xq_final = Xq_scaled.reshape(1, -1) 
    
    # 2. PREDICT (MLP uses all 926 scaled features)
    prediction_index = mlp_model.predict(Xq_final)[0]

    emotion_label = CLASS_LABELS[int(prediction_index)]
    
    return emotion_label


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

print("\n" + "="*60)
print("LIVE MLP EMOTION PREDICTOR DEMO (Best Model)")
print("="*60)

# Load ONLY the necessary artifacts
artifacts = load_mlp_artifacts()

if artifacts is None:
    print("Demo aborted.")
    exit()

# --- Open webcam and run loop ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if not cap.isOpened():
    print("❌ Cannot open camera")
    exit()

print("🎥 Webcam started. Press 'q' to quit.")

# Only one prediction variable needed
current_prediction = '...'
frame_skip_rate = 5
frame_counter = 0

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=7, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # Draw bounding box in green to highlight the chosen model
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        if frame_counter % frame_skip_rate == 0:
            face_crop = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_crop, (48, 48), interpolation=cv2.INTER_LINEAR)
            face_input = face_resized.astype(np.float32) / 255.0 

            # Predict using ONLY the MLP
            current_prediction = predict_mlp_emotion(face_input, artifacts)
        
        # Display the single, best prediction above the face
        text = f"MLP: {current_prediction.upper()}"
        cv2.putText(frame, text, (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("MLP Emotion Predictor", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    
    frame_counter += 1

cap.release()
cv2.destroyAllWindows()