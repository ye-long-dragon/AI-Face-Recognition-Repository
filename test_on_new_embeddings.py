# test_on_new_embeddings.py

import tensorflow as tf
import cv2
import numpy as np
import os
from sklearn.metrics.pairwise import euclidean_distances
import itertools # For combinations to compare internal distances

# --- Configuration ---
MODEL_PATH = "mobile_face_embedding_model.h5"
HAARCASCADE_PATH = "haarcascade_frontalface_default.xml"
IMG_HEIGHT = 160
IMG_WIDTH = 160
RECOGNITION_THRESHOLD = 0.9 # Keep initial for now, we'll learn from diagnostics.

REFERENCE_DATA_DIR = r"testEmbeddings"
CAMERA_INDEX = 1 # Adjust as needed (0, 1, 2, etc.)

# --- 1. Load the Trained Embedding Model ---
print(f"--- Loading Embedding Model from {MODEL_PATH} ---")
try:
    embedding_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    embedding_model.trainable = False
    print("Embedding model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure 'train_model.py' has been run successfully and the model file exists.")
    exit()

# --- 2. Load Haar Cascade for Face Detection ---
print(f"--- Loading Haar Cascade from {HAARCASCADE_PATH} ---")
try:
    if not os.path.exists(HAARCASCADE_PATH):
        raise FileNotFoundError(f"Haar cascade file not found: {HAARCASCADE_PATH}")
    face_cascade = cv2.CascadeClassifier(HAARCASCADE_PATH)
    if face_cascade.empty():
        raise IOError(f"Could not load Haar cascade classifier from {HAARCASCADE_PATH}. It might be corrupted.")
    print("Haar cascade loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR loading Haar cascade: {e}")
    print("\nACTION REQUIRED: Please download 'haarcascade_frontalface_default.xml' from:")
    print("https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml")
    print("And place it in the same directory as this 'test_on_new_embeddings.py' script.")
    exit()

# --- 3. Create Reference Embeddings for New Known Faces (with internal diagnostics) ---
print(f"\n--- Creating Reference Embeddings from {REFERENCE_DATA_DIR} ---")

def preprocess_image_for_embedding(img_path, img_height, img_width):
    """Loads, converts, resizes, and normalizes an image for the embedding model."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_width, img_height))
    img = np.expand_dims(img, axis=0) # Add batch dimension
    img = img / 255.0 # Normalize
    return img

def create_reference_embeddings(model, reference_data_dir, img_height, img_width):
    reference_embeddings = {}
    known_person_names = []

    if not os.path.exists(reference_data_dir):
        print(f"Error: Reference data directory '{reference_data_dir}' not found. Cannot create embeddings.")
        return {}

    for item_name in os.listdir(reference_data_dir):
        item_path = os.path.join(reference_data_dir, item_name)
        if os.path.isdir(item_path):
            known_person_names.append(item_name)

    if not known_person_names:
        print(f"Warning: No subfolders (person names) found in '{reference_data_dir}'.")
        return {}

    print(f"Found {len(known_person_names)} people in '{reference_data_dir}': {known_person_names}")

    for person_name in known_person_names:
        person_path = os.path.join(reference_data_dir, person_name)
        person_image_paths = []
        for img_name in os.listdir(person_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                person_image_paths.append(os.path.join(person_path, img_name))

        if not person_image_paths:
            print(f"No images found for '{person_name}'. Skipping reference embedding creation.")
            continue

        individual_embeddings = {} # Store embeddings for each individual image
        for path in person_image_paths:
            preprocessed_img = preprocess_image_for_embedding(path, img_height, img_width)
            if preprocessed_img is not None:
                embedding = model.predict(preprocessed_img, verbose=0)[0]
                individual_embeddings[path] = embedding
            else:
                print(f"Could not preprocess image {path}. Skipping.")

        if not individual_embeddings:
            print(f"Could not create any valid embeddings for '{person_name}'. Skipping.")
            continue

        # --- Diagnostic: Calculate internal distances for this person ---
        print(f"\n--- Internal distances for '{person_name}': ---")
        embedding_list = list(individual_embeddings.values())
        path_list = list(individual_embeddings.keys())

        if len(embedding_list) >= 2:
            distances = []
            for (i, emb1), (j, emb2) in itertools.combinations(enumerate(embedding_list), 2):
                dist = euclidean_distances([emb1], [emb2])[0][0]
                distances.append(dist)
                print(f"  Dist between '{os.path.basename(path_list[i])}' and '{os.path.basename(path_list[j])}': {dist:.4f}")
            print(f"  Average internal distance for '{person_name}': {np.mean(distances):.4f}")
            print(f"  Max internal distance for '{person_name}': {np.max(distances):.4f}")
        else:
            print(f"  Not enough images (need >= 2) to calculate internal distances for '{person_name}'.")

        # Create the average reference embedding
        reference_embeddings[person_name] = np.mean(embedding_list, axis=0)

    return reference_embeddings, known_person_names # Also return the list of names

REFERENCE_EMBEDDINGS, KNOWN_PERSON_NAMES = create_reference_embeddings(embedding_model, REFERENCE_DATA_DIR, IMG_HEIGHT, IMG_WIDTH)

if not REFERENCE_EMBEDDINGS:
    print("\nWarning: No reference embeddings could be created. Face recognition will not function beyond detection.")
else:
    print(f"\nCreated reference embeddings for {len(REFERENCE_EMBEDDINGS)} known individuals based on '{REFERENCE_DATA_DIR}'.")

# --- 4. Face Recognition Logic for a Single Detected Face ---
def recognize_face_from_frame(face_img_roi, model, reference_embeddings, recognition_threshold):
    face_img_rgb = cv2.cvtColor(face_img_roi, cv2.COLOR_BGR2RGB)
    face_img_resized = cv2.resize(face_img_rgb, (IMG_WIDTH, IMG_HEIGHT))
    face_img_normalized = np.expand_dims(face_img_resized, axis=0) / 255.0

    new_face_embedding = model.predict(face_img_normalized, verbose=0)[0]

    min_distance = float('inf')
    recognized_name = "Unknown"
    all_distances = {} # To store all distances for diagnostics

    for name, ref_embedding in reference_embeddings.items():
        distance = euclidean_distances([new_face_embedding], [ref_embedding])[0][0]
        all_distances[name] = distance # Store for printing
        if distance < min_distance:
            min_distance = distance
            recognized_name = name

    # --- Diagnostic: Print all distances ---
    print("\n--- Live Face vs. Known Person References ---")
    for name, dist in all_distances.items():
        print(f"  Distance to '{name}': {dist:.4f}")
    print(f"  Closest match: '{recognized_name}' at {min_distance:.4f} (Threshold: {recognition_threshold})")
    # --- End Diagnostic ---

    if min_distance < recognition_threshold:
        return recognized_name, min_distance
    else:
        return "Unknown", min_distance

# --- 5. Real-time Webcam Face Detection and Recognition ---
print("\n--- Starting Real-time Face Detection & Recognition ---")
print(f"Using camera index: {CAMERA_INDEX}")
print("Press 'q' to quit.")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Error: Could not open camera with index {CAMERA_INDEX}.")
    print("Please try a different CAMERA_INDEX (e.g., 0, 1, 2, 3, etc.) in the script to find your Redragon camera.")
    exit()
else:
    print(f"Successfully opened camera with index {CAMERA_INDEX}.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from webcam. Exiting.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) > 0: # Only process if at least one face is detected
        # For simplicity, we'll only process the first detected face (largest usually)
        (x, y, w, h) = faces[0]
        face_roi = frame[y:y+h, x:x+w]

        if REFERENCE_EMBEDDINGS:
            name, distance = recognize_face_from_frame(face_roi, embedding_model, REFERENCE_EMBEDDINGS, RECOGNITION_THRESHOLD)
        else:
            name = "Detected (No Refs)"
            distance = 0.0

        color = (0, 255, 0) if name != "Unknown" and name != "Detected (No Refs)" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        label = f"{name}"
        if name != "Detected (No Refs)":
            label += f" ({distance:.2f})"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else: # If no face is detected
        print("\nNo face detected.") # Print less frequently if no face is present for a while


    cv2.imshow('Face Recognition Live Feed', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Real-time recognition stopped.")
