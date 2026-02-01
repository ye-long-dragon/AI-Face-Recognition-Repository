# train_model.py

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.applications import MobileNetV2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Configuration ---
DATA_ROOT_DIR = r"Face Dataset" # The root directory containing the 'Faces' folder
DATA_SUBFOLDER = "Faces"       # The folder that *directly contains* the individual artist folders
DATA_DIR = os.path.join(DATA_ROOT_DIR, DATA_SUBFOLDER) # Full path to the directory with artist folders

IMG_HEIGHT = 160 # MobileNetV2 prefers inputs of 160x160 or larger
IMG_WIDTH = 160
BATCH_SIZE = 32
EMBEDDING_DIM = 128 # The size of our face embedding vector (e.g., 128, 512)
TRIPLET_MARGIN = 0.4 # Margin for Triplet Loss (adjust based on dataset)
EPOCHS = 30 # Adjust as needed, more epochs often better for embeddings
LEARNING_RATE = 0.0001
SEED = 42

MODEL_SAVE_PATH = "mobile_face_embedding_model.h5"

# --- 1. Data Preparation and Triplet Generator ---
print("--- Preparing Data and Triplet Generator ---")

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
print(f"Detected {NUM_CLASSES} classes (folder names): {CLASS_NAMES}")


all_image_paths = []
all_image_labels = [] # Integer labels

label_encoder = LabelEncoder()
label_encoder.fit(CLASS_NAMES)

print(f"Scanning images in: {DATA_DIR}")
for class_name in CLASS_NAMES:
    class_path = os.path.join(DATA_DIR, class_name)
    if not os.path.exists(class_path):
        print(f"Warning: Directory for '{class_name}' not found at '{class_path}'. Skipping.")
        continue
    label_id = label_encoder.transform([class_name])[0]

    for img_name in os.listdir(class_path):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            all_image_paths.append(os.path.join(class_path, img_name))
            all_image_labels.append(label_id)

if not all_image_paths:
    raise ValueError(f"No images found in {DATA_DIR}. Please check the path and directory structure.")

print(f"Total images found: {len(all_image_paths)}")

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_image_paths, all_image_labels, test_size=0.2, random_state=SEED, stratify=all_image_labels
)

print(f"Training images: {len(train_paths)}")
print(f"Validation images: {len(val_paths)}")

train_images_by_class = {i: [] for i in range(NUM_CLASSES)}
for path, label in zip(train_paths, train_labels):
    train_images_by_class[label].append(path)

val_images_by_class = {i: [] for i in range(NUM_CLASSES)}
for path, label in zip(val_paths, val_labels):
    val_images_by_class[label].append(path)

train_images_by_class = {k: v for k, v in train_images_by_class.items() if len(v) >= 2}
val_images_by_class = {k: v for k, v in val_images_by_class.items() if len(v) >= 2}

if not train_images_by_class:
    raise ValueError("Not enough classes with at least 2 images for training triplets. Please check your dataset.")

class TripletGenerator(tf.keras.utils.Sequence):
    def __init__(self, image_paths_by_class, img_height, img_width, batch_size, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.image_paths_by_class = image_paths_by_class
        self.img_height = img_height
        self.img_width = img_width
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.available_classes = list(self.image_paths_by_class.keys())
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.available_classes) / self.batch_size)) * 10

    def on_epoch_end(self):
        random.shuffle(self.available_classes)

    def _get_random_image_from_class(self, class_idx):
        if not self.image_paths_by_class.get(class_idx):
            raise ValueError(f"Class {class_idx} has no images in _get_random_image_from_class.")
        return random.choice(self.image_paths_by_class[class_idx])

    def _load_and_preprocess_image(self, image_path):
        img = tf.io.read_file(image_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (self.img_height, self.img_width))
        img = tf.cast(img, tf.float32) / 255.0
        return img

    def __getitem__(self, index):
        anchor_batch = []
        positive_batch = []
        negative_batch = []

        for _ in range(self.batch_size):
            try:
                anchor_class_idx = random.choice(self.available_classes)

                if len(self.image_paths_by_class[anchor_class_idx]) < 2:
                    continue

                anchor_path, positive_path = random.sample(self.image_paths_by_class[anchor_class_idx], 2)

                negative_class_options = [c for c in self.available_classes if c != anchor_class_idx]
                if not negative_class_options:
                    continue

                negative_class_idx = random.choice(negative_class_options)
                negative_path = self._get_random_image_from_class(negative_class_idx)

                anchor_batch.append(self._load_and_preprocess_image(anchor_path))
                positive_batch.append(self._load_and_preprocess_image(positive_path))
                negative_batch.append(self._load_and_preprocess_image(negative_path))
            except Exception as e:
                print(f"Warning: Triplet generation issue - {e}. Skipping a triplet.")
                continue

        # --- FIX START: Ensure inputs are a tuple of tensors, not a list ---
        # Also ensure dummy_y_true is correctly shaped.
        if not anchor_batch:
            dummy_images = tf.zeros((self.batch_size, self.img_height, self.img_width, 3), dtype=tf.float32)
            dummy_y_true = tf.zeros((self.batch_size,), dtype=tf.float32)
            # Return a tuple of dummy images
            return (dummy_images, dummy_images, dummy_images), dummy_y_true
        else:
            stacked_anchor = tf.stack(anchor_batch)
            stacked_positive = tf.stack(positive_batch)
            stacked_negative = tf.stack(negative_batch)
            dummy_y_true = tf.zeros((len(anchor_batch),), dtype=tf.float32)
            # Return a tuple of the stacked image tensors
            return (stacked_anchor, stacked_positive, stacked_negative), dummy_y_true
        # --- FIX END ---

    # --- ADDED: output_signature property for Keras Sequence compatibility ---
    @property
    def output_signature(self):
        image_spec = tf.TensorSpec(shape=(None, self.img_height, self.img_width, 3), dtype=tf.float32)
        target_spec = tf.TensorSpec(shape=(None,), dtype=tf.float32)
        # The output signature matches the (inputs, targets) format of __getitem__
        return (image_spec, image_spec, image_spec), target_spec
    # --- END ADDED ---


train_generator = TripletGenerator(train_images_by_class, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, NUM_CLASSES)
val_generator = TripletGenerator(val_images_by_class, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, NUM_CLASSES)
print("Triplet data generators created.")

# --- 2. Define the Embedding Model (MobileNetV2 Base) ---
print("\n--- Defining MobileNetV2-based embedding model ---")

base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Ensure the Input layer is a tuple if the model expects multiple inputs
# However, our embedding_model expects a single input, so this is fine.
inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
outputs = Dense(EMBEDDING_DIM)(x)

embedding_model = Model(inputs, outputs, name="FaceEmbeddingModel")
embedding_model.summary()
print("Embedding model architecture defined.")

# --- 3. Custom Model for Triplet Training ---
class TripletModel(Model):
    def __init__(self, embedding_model, margin=TRIPLET_MARGIN):
        super(TripletModel, self).__init__()
        self.embedding_model = embedding_model
        self.margin = margin
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @tf.function
    def train_step(self, data):
        # Data is now expected to be `((anchor_img, positive_img, negative_img), dummy_y_true)`
        anchor_img, positive_img, negative_img = data[0]

        with tf.GradientTape() as tape:
            anchor_embedding = self.embedding_model(anchor_img, training=True)
            positive_embedding = self.embedding_model(positive_img, training=True)
            negative_embedding = self.embedding_model(negative_img, training=True)

            pos_dist = tf.reduce_sum(tf.square(anchor_embedding - positive_embedding), axis=1)
            neg_dist = tf.reduce_sum(tf.square(anchor_embedding - negative_embedding), axis=1)

            loss = tf.maximum(0.0, pos_dist - neg_dist + self.margin)
            loss = tf.reduce_mean(loss)

        gradients = tape.gradient(loss, self.embedding_model.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.embedding_model.trainable_weights))

        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    @tf.function
    def test_step(self, data):
        anchor_img, positive_img, negative_img = data[0]

        anchor_embedding = self.embedding_model(anchor_img, training=False)
        positive_embedding = self.embedding_model(positive_img, training=False)
        negative_embedding = self.embedding_model(negative_img, training=False)

        pos_dist = tf.reduce_sum(tf.square(anchor_embedding - positive_embedding), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor_embedding - negative_embedding), axis=1)

        loss = tf.maximum(0.0, pos_dist - neg_dist + self.margin)
        loss = tf.reduce_mean(loss)

        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    @property
    def metrics(self):
        return [self.loss_tracker]

triplet_training_model = TripletModel(embedding_model, margin=TRIPLET_MARGIN)
triplet_training_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE))
print("Triplet training model compiled.")

# --- 4. Train the Triplet Model ---
print("\n--- Starting Triplet Model Training ---")
history = triplet_training_model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator
)
print("Triplet model training complete.")

# Plotting loss
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Training Loss')
if 'val_loss' in history.history:
    plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('Training and Validation Triplet Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()

# --- 5. Save the Embedding Model ---
embedding_model.save(MODEL_SAVE_PATH)
print(f"Embedding model saved to {MODEL_SAVE_PATH}")
