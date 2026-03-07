# train_model.py (Improved)
#
# Key changes vs original:
#   1. L2 normalization added to model output
#   2. Data augmentation (flip, brightness, contrast) for better generalization
#   3. Two-phase training: frozen base first, then fine-tune last 30 layers
#   4. Lower triplet margin (0.2) for tighter embedding clusters
#   5. More epochs per phase
#   6. Auto-converts to TFLite at the end (no separate script needed)

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Layer
from tensorflow.keras.applications import MobileNetV2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# Custom L2 normalization layer — avoids Lambda serialization issues
class L2Normalize(Layer):
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=1)

    def get_config(self):
        return super().get_config()

# =============================================================================
# Configuration
# =============================================================================
DATA_ROOT_DIR   = r"Face Dataset"
DATA_SUBFOLDER  = "Faces"
DATA_DIR        = os.path.join(DATA_ROOT_DIR, DATA_SUBFOLDER)

IMG_HEIGHT      = 160
IMG_WIDTH       = 160
BATCH_SIZE      = 32
EMBEDDING_DIM   = 128
SEED            = 42

# --- Phase 1: Train only the Dense head (base frozen) ---
PHASE1_EPOCHS        = 80
PHASE1_LR            = 0.0001
PHASE1_MARGIN        = 0.3

# --- Phase 2: Fine-tune top layers of MobileNetV2 ---
PHASE2_EPOCHS        = 40
PHASE2_LR            = 0.00001   # Must be much smaller than Phase 1
PHASE2_MARGIN        = 0.2       # Tighter margin for better separation
FINETUNE_FROM_LAYER  = -30       # Unfreeze last 30 layers of MobileNetV2

MODEL_SAVE_PATH      = "mobile_face_embedding_model.h5"
TFLITE_SAVE_PATH     = "mobile_face_embedding_model.tflite"

# =============================================================================
# 1. Data Preparation
# =============================================================================
print("--- Preparing Data ---")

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
print(f"Detected {NUM_CLASSES} classes: {CLASS_NAMES}")

label_encoder = LabelEncoder()
label_encoder.fit(CLASS_NAMES)

all_image_paths  = []
all_image_labels = []

print(f"Scanning images in: {DATA_DIR}")
for class_name in CLASS_NAMES:
    class_path = os.path.join(DATA_DIR, class_name)
    if not os.path.exists(class_path):
        print(f"  Warning: '{class_name}' folder not found. Skipping.")
        continue
    label_id = label_encoder.transform([class_name])[0]
    for img_name in os.listdir(class_path):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            all_image_paths.append(os.path.join(class_path, img_name))
            all_image_labels.append(label_id)

if not all_image_paths:
    raise ValueError(f"No images found in {DATA_DIR}. Check your folder structure.")

print(f"Total images found: {len(all_image_paths)}")

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_image_paths, all_image_labels,
    test_size=0.2, random_state=SEED, stratify=all_image_labels
)
print(f"Train: {len(train_paths)} | Val: {len(val_paths)}")

def build_class_dict(paths, labels):
    d = {}
    for path, label in zip(paths, labels):
        d.setdefault(label, []).append(path)
    return {k: v for k, v in d.items() if len(v) >= 2}

train_images_by_class = build_class_dict(train_paths, train_labels)
val_images_by_class   = build_class_dict(val_paths,   val_labels)

if not train_images_by_class:
    raise ValueError("Not enough classes with >= 2 images. Check your dataset.")

# =============================================================================
# 2. Triplet Generator with Data Augmentation
# =============================================================================
class TripletGenerator(tf.keras.utils.Sequence):
    def __init__(self, image_paths_by_class, img_height, img_width,
                 batch_size, num_classes, augment=False, **kwargs):
        super().__init__(**kwargs)
        self.image_paths_by_class = image_paths_by_class
        self.img_height   = img_height
        self.img_width    = img_width
        self.batch_size   = batch_size
        self.num_classes  = num_classes
        self.augment      = augment
        self.available_classes = list(self.image_paths_by_class.keys())
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.available_classes) / self.batch_size)) * 10

    def on_epoch_end(self):
        random.shuffle(self.available_classes)

    def _load_and_preprocess(self, image_path):
        img = tf.io.read_file(image_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (self.img_height, self.img_width))
        img = tf.cast(img, tf.float32) / 255.0

        # Data augmentation — only applied during training
        if self.augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, max_delta=0.15)
            img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
            img = tf.image.random_saturation(img, lower=0.85, upper=1.15)
            img = tf.clip_by_value(img, 0.0, 1.0)

        return img

    def __getitem__(self, index):
        anchor_batch   = []
        positive_batch = []
        negative_batch = []

        for _ in range(self.batch_size):
            try:
                anchor_class = random.choice(self.available_classes)
                if len(self.image_paths_by_class[anchor_class]) < 2:
                    continue

                anchor_path, positive_path = random.sample(
                    self.image_paths_by_class[anchor_class], 2)

                neg_options = [c for c in self.available_classes if c != anchor_class]
                if not neg_options:
                    continue

                negative_class = random.choice(neg_options)
                negative_path  = random.choice(self.image_paths_by_class[negative_class])

                anchor_batch.append(self._load_and_preprocess(anchor_path))
                positive_batch.append(self._load_and_preprocess(positive_path))
                negative_batch.append(self._load_and_preprocess(negative_path))

            except Exception as e:
                print(f"  Warning: Triplet generation issue - {e}. Skipping.")
                continue

        if not anchor_batch:
            dummy = tf.zeros((self.batch_size, self.img_height, self.img_width, 3), tf.float32)
            return (dummy, dummy, dummy), tf.zeros((self.batch_size,), tf.float32)

        return (
            tf.stack(anchor_batch),
            tf.stack(positive_batch),
            tf.stack(negative_batch)
        ), tf.zeros((len(anchor_batch),), tf.float32)

# Training generator uses augmentation, validation does not
train_generator = TripletGenerator(
    train_images_by_class, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, NUM_CLASSES, augment=True)
val_generator = TripletGenerator(
    val_images_by_class, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, NUM_CLASSES, augment=False)

print("Triplet generators created.")

# =============================================================================
# 3. Build Embedding Model with L2 Normalization
# =============================================================================
print("\n--- Building Embedding Model ---")

base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Frozen for Phase 1

inputs  = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x       = base_model(inputs, training=False)
x       = GlobalAveragePooling2D()(x)
x       = Dense(EMBEDDING_DIM)(x)

# L2 normalization — makes all embeddings unit length
# Euclidean distance on unit vectors == meaningful similarity measure
outputs = L2Normalize(name="l2_norm")(x)

embedding_model = Model(inputs, outputs, name="FaceEmbeddingModel")
embedding_model.summary()

# =============================================================================
# 4. Triplet Training Model
# =============================================================================
class TripletModel(Model):
    def __init__(self, embedding_model, margin):
        super().__init__()
        self.embedding_model = embedding_model
        self.margin          = margin
        self.loss_tracker    = tf.keras.metrics.Mean(name="loss")

    @tf.function
    def train_step(self, data):
        anchor_img, positive_img, negative_img = data[0]
        with tf.GradientTape() as tape:
            a_emb = self.embedding_model(anchor_img,   training=True)
            p_emb = self.embedding_model(positive_img, training=True)
            n_emb = self.embedding_model(negative_img, training=True)

            pos_dist = tf.reduce_sum(tf.square(a_emb - p_emb), axis=1)
            neg_dist = tf.reduce_sum(tf.square(a_emb - n_emb), axis=1)
            loss     = tf.reduce_mean(tf.maximum(0.0, pos_dist - neg_dist + self.margin))

        grads = tape.gradient(loss, self.embedding_model.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.embedding_model.trainable_weights))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    @tf.function
    def test_step(self, data):
        anchor_img, positive_img, negative_img = data[0]
        a_emb = self.embedding_model(anchor_img,   training=False)
        p_emb = self.embedding_model(positive_img, training=False)
        n_emb = self.embedding_model(negative_img, training=False)

        pos_dist = tf.reduce_sum(tf.square(a_emb - p_emb), axis=1)
        neg_dist = tf.reduce_sum(tf.square(a_emb - n_emb), axis=1)
        loss     = tf.reduce_mean(tf.maximum(0.0, pos_dist - neg_dist + self.margin))

        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    @property
    def metrics(self):
        return [self.loss_tracker]

# =============================================================================
# 5. Phase 1 — Train Dense Head Only (Base Frozen)
# =============================================================================
print("\n========== PHASE 1: Training Dense Head (Base Frozen) ==========")

triplet_model = TripletModel(embedding_model, margin=PHASE1_MARGIN)
triplet_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR))

history1 = triplet_model.fit(
    train_generator,
    epochs=PHASE1_EPOCHS,
    validation_data=val_generator
)
print("Phase 1 complete.")

# =============================================================================
# 6. Phase 2 — Fine-tune Top Layers of MobileNetV2
# =============================================================================
print("\n========== PHASE 2: Fine-tuning Top MobileNetV2 Layers ==========")

# Unfreeze the whole base model first, then re-freeze bottom layers
base_model.trainable = True
for layer in base_model.layers[:FINETUNE_FROM_LAYER]:
    layer.trainable = False

# Count how many layers are now trainable
trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"  Trainable MobileNetV2 layers: {trainable_count} / {len(base_model.layers)}")

# Recompile with lower LR and tighter margin
triplet_model_ft = TripletModel(embedding_model, margin=PHASE2_MARGIN)
triplet_model_ft.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR))

history2 = triplet_model_ft.fit(
    train_generator,
    epochs=PHASE2_EPOCHS,
    validation_data=val_generator
)
print("Phase 2 complete.")

# =============================================================================
# 7. Plot Training Loss (Both Phases)
# =============================================================================
all_train_loss = history1.history['loss'] + history2.history['loss']
all_val_loss   = history1.history.get('val_loss', []) + history2.history.get('val_loss', [])

plt.figure(figsize=(10, 4))
plt.plot(all_train_loss, label='Training Loss')
if all_val_loss:
    plt.plot(all_val_loss, label='Validation Loss')
plt.axvline(x=PHASE1_EPOCHS - 1, color='gray', linestyle='--', label='Fine-tune starts')
plt.legend()
plt.title('Triplet Loss — Phase 1 (frozen) + Phase 2 (fine-tuned)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.tight_layout()
plt.savefig('training_loss.png')
plt.show()
print("Loss plot saved to training_loss.png")

# =============================================================================
# 8. Save H5 Model
# =============================================================================
embedding_model.save(MODEL_SAVE_PATH)
print(f"\nH5 model saved to: {MODEL_SAVE_PATH}")

# =============================================================================
# 9. Convert to TFLite (replaces convert_to_tflite.py)
# =============================================================================
print(f"\n--- Converting to TFLite ---")

converter = tf.lite.TFLiteConverter.from_keras_model(embedding_model)

# Optional: uncomment for smaller model size (~2x smaller, slight accuracy tradeoff)
# converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(TFLITE_SAVE_PATH, "wb") as f:
    f.write(tflite_model)

size_mb = os.path.getsize(TFLITE_SAVE_PATH) / (1024 * 1024)
print(f"TFLite model saved to: {TFLITE_SAVE_PATH} ({size_mb:.2f} MB)")
print("\nDone! Copy the .tflite file to your Android app's assets/ folder.")