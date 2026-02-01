# test_on_opencv.py

import tensorflow as tf
import cv2
import numpy as np
import os
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import LabelEncoder

# --- Configuration ---
# Your dataset path configuration
DATA_ROOT_DIR = r"Face Dataset"
DATA_SUBFOLDER = "Faces"
DATA_DIR = os.path.join(DATA_ROOT_DIR, DATA_SUBFOLDER)

# Paths for the trained model and Haar cascade file
MODEL_PATH = "mobile_face_embedding_model.h5"
HAARCASCADE_PATH = "haarcascade_frontalface_default.xml" # CRITICAL: This file MUST be in the same directory as this script.
IMG_HEIGHT = 160
IMG_WIDTH = 160
RECOGNITION_THRESHOLD = 0.9 # Adjust this value (e.g., 0.6 to 1.0) based on your model's performance
                             # Lower threshold means stricter match, higher means more lenient.

# Get class names from the provided list (must match what was used in train_model.py)
RAW_CLASS_NAMES = [
    "Akshay Kumar_#", "Alexandra Daddario_#", "Alia Bhatt_#", "Amitabh Bachchan_#",
    "Andy Samberg_#", "Anushka Sharma_#", "Billie Eilish_#", "Brad Pitt_#",
    "Camila Cabello_#", "Charlize Theron_#", "Claire Holt_#", "Courtney Cox_#",
    "Dwayne Johnson_#", "Elizabeth Olsen_#", "Ellen Degeneres_#", "Henry Cavill_#",
    "Hrithik Roshan_#", "Hugh Jackman_#", "Jessica Alba_#", "Kashyap_#",
    "Lisa Kudrow_#", "Margot Robbie_#", "Marmik_#", "Natalie Portman_#",
    "Priyanka Chopra_#", "Robert Downey Jr_#", "Roger Federer_#", "Tom Cruise_#",
    "Vijay Deverakonda_#", "Virat Kohli_#", "Zac Efron_#"
]
CLASS_NAMES = [name.replace('_#', '').strip() for name in RAW_CLASS_NAMES]
NUM_CLASSES = len(CLASS_NAMES)

# --- 1. Load the Trained Embedding Model ---
print(f"--- Loading Embedding Model from {MODEL_PATH} ---")
try:
    # Use compile=False because the saved embedding_model was not explicitly compiled
    # (only the TripletModel wrapper was). This suppresses the Keras warning.
    embedding_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    embedding_model.trainable = False # Ensure the model is in inference mode
    print("Embedding model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure 'train_model.py' has been run successfully and the model file exists.")
    exit()

# --- 2. Load Haar Cascade for Face Detection ---
print(f"--- Loading Haar Cascade from {HAARCASCADE_PATH} ---")
try:
    # Check if the Haar cascade XML file actually exists at the specified path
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
    print("And place it in the same directory as this 'test_on_opencv.py' script.")
    exit()

# --- 3. Create Reference Embeddings for Known Faces ---
print(f"--- Creating Reference Embeddings from {DATA_DIR} ---")

def create_reference_embeddings(model, data_dir, class_names, img_height, img_width):
    reference_embeddings = {}
    person_image_paths = {name: [] for name in class_names}

    # Although not directly used for embedding, label_encoder ensures consistency in mapping
    label_encoder = LabelEncoder()
    label_encoder.fit(class_names)

    # Collect all image paths for each person from the dataset
    for class_name in class_names:
        class_path = os.path.join(data_dir, class_name)
        if not os.path.exists(class_path):
            print(f"Warning: Directory for '{class_name}' not found at '{class_path}'. Skipping for reference embeddings.")
            continue
        for img_name in os.listdir(class_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                person_image_paths[class_name].append(os.path.join(class_path, img_name))

    # Compute and average embeddings for each person
    for class_name, img_paths in person_image_paths.items():
        if not img_paths:
            print(f"No images found for {class_name}. Skipping reference embedding creation.")
            continue

        person_embeddings = []
        for path in img_paths:
            try:
                img = cv2.imread(path)
                if img is None:
                    print(f"Could not read image: {path}. Skipping.")
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert to RGB (expected by TensorFlow models)
                img = cv2.resize(img, (img_width, img_height))
                img = np.expand_dims(img, axis=0) # Add batch dimension (1, H, W, C)
                img = img / 255.0 # Normalize pixel values to [0, 1]

                embedding = model.predict(img, verbose=0)[0] # Get the embedding vector (remove batch dim)
                person_embeddings.append(embedding)
            except Exception as e:
                print(f"Error processing image {path} for reference embedding: {e}")
                continue

        if person_embeddings:
            # Average embeddings for a more robust reference point for each person
            reference_embeddings[class_name] = np.mean(person_embeddings, axis=0)
        else:
            print(f"Could not create reference embedding for {class_name} due to image errors or lack of valid images.")

    return reference_embeddings

REFERENCE_EMBEDDINGS = create_reference_embeddings(embedding_model, DATA_DIR, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH)

if not REFERENCE_EMBEDDINGS:
    print("Warning: No reference embeddings could be created. Face recognition will not function beyond detection.")
else:
    print(f"Created reference embeddings for {len(REFERENCE_EMBEDDINGS)} known individuals.")

# --- 4. Face Recognition Logic for a Single Detected Face ---
def recognize_face_from_frame(face_img_roi, model, reference_embeddings, class_names, recognition_threshold):
    """
    Detects a face in an image ROI and attempts to recognize it.
    Args:
        face_img_roi (np.array): The cropped image region containing a detected face (BGR format).
        model (tf.keras.Model): The trained face embedding model.
        reference_embeddings (dict): Dictionary of known person_name: embedding_vector.
        class_names (list): List of known class names.
        recognition_threshold (float): Distance threshold for recognition.
    Returns:
        tuple: (recognized_name: str, distance: float)
    """
    # Preprocess the detected face image for the model
    face_img_rgb = cv2.cvtColor(face_img_roi, cv2.COLOR_BGR2RGB) # Convert to RGB (model expects)
    face_img_resized = cv2.resize(face_img_rgb, (IMG_WIDTH, IMG_HEIGHT)) # Resize to model input size
    face_img_normalized = np.expand_dims(face_img_resized, axis=0) / 255.0 # Add batch dim and normalize

    # Get embedding for the new face
    new_face_embedding = model.predict(face_img_normalized, verbose=0)[0]

    min_distance = float('inf')
    recognized_name = "Unknown"

    # Compare to all stored reference embeddings
    for name, ref_embedding in reference_embeddings.items():
        # Calculate Euclidean distance between the new face embedding and reference embedding
        distance = euclidean_distances([new_face_embedding], [ref_embedding])[0][0]
        if distance < min_distance:
            min_distance = distance
            recognized_name = name

    # Determine if the closest match is below the recognition threshold
    if min_distance < recognition_threshold:
        return recognized_name, min_distance
    else:
        return "Unknown", min_distance # If no match below threshold, it's "Unknown"

# --- 5. Real-time Webcam Face Detection and Recognition ---
print("\n--- Starting Real-time Face Detection & Recognition ---")
print("Press 'q' to quit.")

cap = cv2.VideoCapture(1) # 0 for default webcam, or provide a video file path

if not cap.isOpened():
    print("Error: Could not open webcam. Make sure it's connected and not in use by another application.")
    exit()

while True:
    ret, frame = cap.read() # Read a frame from the webcam
    if not ret:
        print("Error: Could not read frame from webcam. Exiting.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # Convert frame to grayscale for Haar cascade detector
    
    # Perform face detection using the Haar cascade classifier
    # scaleFactor: Parameter specifying how much the image size is reduced at each image scale.
    # minNeighbors: Parameter specifying how many neighbors each candidate rectangle should have to retain it.
    # minSize: Minimum possible object size. Objects smaller than that are ignored.
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)) # Increased minSize for better robustness

    for (x, y, w, h) in faces:
        # Extract the face region of interest (ROI) from the original color frame
        face_roi = frame[y:y+h, x:x+w]

        # Perform recognition only if reference embeddings exist
        if REFERENCE_EMBEDDINGS:
            name, distance = recognize_face_from_frame(face_roi, embedding_model, REFERENCE_EMBEDDINGS, CLASS_NAMES, RECOGNITION_THRESHOLD)
        else:
            name = "Detected (No Refs)"
            distance = 0.0 # Dummy value as no recognition was performed

        # Draw bounding box and display label
        color = (0, 255, 0) if name != "Unknown" and name != "Detected (No Refs)" else (0, 0, 255) # Green for known, Red for unknown/no refs
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Display name and confidence/distance
        label = f"{name}"
        if name != "Detected (No Refs)":
            label += f" ({distance:.2f})"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow('Face Recognition Live Feed', frame) # Display the frame

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
print("Real-time recognition stopped.")
