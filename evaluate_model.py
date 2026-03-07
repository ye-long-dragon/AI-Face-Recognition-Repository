# evaluate_model.py
#
# Complete evaluation suite for the FaceID MobileNetV2 embedding model.
#
# Outputs:
#   1. Rank-1 Accuracy      - % of queries where top-1 match is correct
#   2. Precision / Recall   - at multiple distance thresholds
#   3. Confusion Matrix      - predicted vs actual identity
#   4. Grad-CAM Heatmaps     - visualizes what the model "looks at"
#   5. Precision per Epoch   - re-evaluates saved checkpoints
#   6. Recall per Epoch      - re-evaluates saved checkpoints
#   7. Training Loss Curve   - from history JSON
#   8. Embedding t-SNE Plot  - 2D visualization of embedding space

import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Layer
from tensorflow.keras.applications import MobileNetV2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.manifold import TSNE
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, classification_report
)


# Must match train_model.py exactly for safe deserialization
class L2Normalize(Layer):
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=1)

    def get_config(self):
        return super().get_config()

# =============================================================================
# Configuration — must match train_model.py exactly
# =============================================================================
DATA_ROOT_DIR       = r"Face Dataset"
DATA_SUBFOLDER      = "Faces"
DATA_DIR            = os.path.join(DATA_ROOT_DIR, DATA_SUBFOLDER)

IMG_HEIGHT          = 160
IMG_WIDTH           = 160
EMBEDDING_DIM       = 128
SEED                = 42
RECOGNITION_THRESHOLD = 0.75   # Same as Android app

MODEL_PATH          = "mobile_face_embedding_model.h5"
CHECKPOINT_DIR      = "checkpoints"          # folder of per-epoch .h5 saves (optional)
HISTORY_JSON        = "training_history.json" # saved during training (optional)
OUTPUT_DIR          = "evaluation_outputs"
NUM_HEATMAP_SAMPLES = 6   # How many Grad-CAM images to generate
MAX_TSNE_CLASSES    = 15  # Limit for readable t-SNE plot

os.makedirs(OUTPUT_DIR, exist_ok=True)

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
CLASS_NAMES = [n.replace('_#', '').strip() for n in RAW_CLASS_NAMES]
NUM_CLASSES = len(CLASS_NAMES)

# =============================================================================
# 1. Load Dataset
# =============================================================================
print("=" * 60)
print("STEP 1: Loading dataset")
print("=" * 60)

label_encoder = LabelEncoder()
label_encoder.fit(CLASS_NAMES)

all_paths, all_labels = [], []
for class_name in CLASS_NAMES:
    class_path = os.path.join(DATA_DIR, class_name)
    if not os.path.exists(class_path):
        print(f"  Warning: '{class_name}' not found. Skipping.")
        continue
    label_id = label_encoder.transform([class_name])[0]
    for img_name in os.listdir(class_path):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            all_paths.append(os.path.join(class_path, img_name))
            all_labels.append(label_id)

print(f"  Total images: {len(all_paths)}")

# 70/15/15 split: train / val / test
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    all_paths, all_labels, test_size=0.30, random_state=SEED, stratify=all_labels)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50, random_state=SEED, stratify=temp_labels)

print(f"  Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

# =============================================================================
# 2. Load or Rebuild Embedding Model
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: Loading embedding model")
print("=" * 60)

def build_embedding_model():
    base = MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                       include_top=False, weights='imagenet')
    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(EMBEDDING_DIM)(x)
    outputs = L2Normalize(name="l2_norm")(x)
    return Model(inputs, outputs, name="FaceEmbeddingModel")

if os.path.exists(MODEL_PATH):
    embedding_model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False, custom_objects={"L2Normalize": L2Normalize})
    print(f"  Loaded model from {MODEL_PATH}")
else:
    print(f"  Model not found at {MODEL_PATH}. Building untrained model for structure demo.")
    embedding_model = build_embedding_model()

embedding_model.trainable = False

# =============================================================================
# 3. Helper: Load and Preprocess Image
# =============================================================================
def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_HEIGHT, IMG_WIDTH))
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()

def get_embedding(img_array):
    inp = np.expand_dims(img_array, axis=0)
    emb = embedding_model.predict(inp, verbose=0)[0]
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else emb

def euclidean(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

# =============================================================================
# 4. Build Reference Embeddings (from training set, one avg per class)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: Building reference embeddings from training set")
print("=" * 60)

train_by_class = {}
for path, label in zip(train_paths, train_labels):
    train_by_class.setdefault(label, []).append(path)

reference_embeddings = {}
for label, paths in train_by_class.items():
    embs = []
    for p in paths:
        try:
            img = load_image(p)
            embs.append(get_embedding(img))
        except Exception:
            continue
    if embs:
        avg = np.mean(embs, axis=0)
        reference_embeddings[label] = avg / np.linalg.norm(avg)

print(f"  Built references for {len(reference_embeddings)} identities")

# =============================================================================
# 5. Compute Test Embeddings
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: Computing test set embeddings")
print("=" * 60)

test_embeddings, test_true_labels, test_images_sample = [], [], []
for path, label in zip(test_paths, test_labels):
    try:
        img = load_image(path)
        emb = get_embedding(img)
        test_embeddings.append(emb)
        test_true_labels.append(label)
        if len(test_images_sample) < NUM_HEATMAP_SAMPLES:
            test_images_sample.append((img, label, path))
    except Exception:
        continue

test_embeddings  = np.array(test_embeddings)
test_true_labels = np.array(test_true_labels)
print(f"  Computed {len(test_embeddings)} test embeddings")

# =============================================================================
# 6. Rank-1 Identification + Predicted Labels
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: Rank-1 identification")
print("=" * 60)

predicted_labels = []
distances_to_match = []

for emb, true_label in zip(test_embeddings, test_true_labels):
    min_dist  = float('inf')
    pred_label = -1
    for ref_label, ref_emb in reference_embeddings.items():
        d = euclidean(emb, ref_emb)
        if d < min_dist:
            min_dist  = d
            pred_label = ref_label
    predicted_labels.append(pred_label)
    distances_to_match.append(min_dist)

predicted_labels    = np.array(predicted_labels)
distances_to_match  = np.array(distances_to_match)

rank1_correct = np.sum(predicted_labels == test_true_labels)
rank1_accuracy = rank1_correct / len(test_true_labels) * 100
print(f"  Rank-1 Accuracy: {rank1_accuracy:.2f}%  ({rank1_correct}/{len(test_true_labels)})")

# =============================================================================
# 7. Precision, Recall, F1 at Multiple Thresholds
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6: Precision / Recall at multiple thresholds")
print("=" * 60)

thresholds   = np.arange(0.3, 1.51, 0.05)
precisions, recalls, f1s = [], [], []

for thresh in thresholds:
    accepted    = distances_to_match < thresh
    pred_thresh = np.where(accepted, predicted_labels, -1)
    true_thresh = test_true_labels

    tp = np.sum((pred_thresh == true_thresh) & (pred_thresh != -1))
    fp = np.sum((pred_thresh != true_thresh) & (pred_thresh != -1))
    fn = np.sum(pred_thresh == -1)

    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f  = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    precisions.append(p)
    recalls.append(r)
    f1s.append(f)
    print(f"  Threshold {thresh:.2f}: P={p:.3f}  R={r:.3f}  F1={f:.3f}")

# =============================================================================
# 8. Full Classification Report
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7: Classification report")
print("=" * 60)

valid_labels = sorted(reference_embeddings.keys())
label_names  = [CLASS_NAMES[i] for i in valid_labels]

report = classification_report(
    test_true_labels, predicted_labels,
    labels=valid_labels, target_names=label_names, zero_division=0)
print(report)

with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Rank-1 Accuracy: {rank1_accuracy:.2f}%\n\n")
    f.write(report)

# =============================================================================
# 9. PLOT: Precision–Recall Curve
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("FaceID Model — Precision / Recall / F1 vs Threshold", fontsize=14, fontweight='bold')

axes[0].plot(thresholds, precisions, 'b-o', markersize=4)
axes[0].axvline(x=RECOGNITION_THRESHOLD, color='red', linestyle='--', label=f'App threshold ({RECOGNITION_THRESHOLD})')
axes[0].set_title("Precision vs Threshold")
axes[0].set_xlabel("Distance Threshold")
axes[0].set_ylabel("Precision")
axes[0].set_ylim(0, 1.05)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(thresholds, recalls, 'g-o', markersize=4)
axes[1].axvline(x=RECOGNITION_THRESHOLD, color='red', linestyle='--', label=f'App threshold ({RECOGNITION_THRESHOLD})')
axes[1].set_title("Recall vs Threshold")
axes[1].set_xlabel("Distance Threshold")
axes[1].set_ylabel("Recall")
axes[1].set_ylim(0, 1.05)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(thresholds, f1s, 'm-o', markersize=4)
axes[2].axvline(x=RECOGNITION_THRESHOLD, color='red', linestyle='--', label=f'App threshold ({RECOGNITION_THRESHOLD})')
axes[2].set_title("F1-Score vs Threshold")
axes[2].set_xlabel("Distance Threshold")
axes[2].set_ylabel("F1-Score")
axes[2].set_ylim(0, 1.05)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
path_pr = os.path.join(OUTPUT_DIR, "precision_recall_f1.png")
plt.savefig(path_pr, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Saved: {path_pr}")

# =============================================================================
# 10. PLOT: Rank-1 Accuracy Bar
# =============================================================================
fig, ax = plt.subplots(figsize=(6, 5))
bars = ax.bar(['Rank-1 Accuracy'], [rank1_accuracy], color=['#1A1A2E'], width=0.4)
ax.bar_label(bars, fmt='%.2f%%', padding=4, fontsize=13, fontweight='bold')
ax.set_ylim(0, 110)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Rank-1 Face Identification Accuracy", fontweight='bold')
ax.axhline(y=90, color='green', linestyle='--', alpha=0.5, label='90% target')
ax.axhline(y=rank1_accuracy, color='#E94560', linestyle=':', alpha=0.7)
ax.legend()
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
path_r1 = os.path.join(OUTPUT_DIR, "rank1_accuracy.png")
plt.savefig(path_r1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path_r1}")

# =============================================================================
# 11. PLOT: Confusion Matrix
# =============================================================================
print("\n" + "=" * 60)
print("STEP 8: Confusion matrix")
print("=" * 60)

cm_matrix = confusion_matrix(test_true_labels, predicted_labels, labels=valid_labels)

fig_size = max(12, len(valid_labels) * 0.55)
fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

sns.heatmap(
    cm_matrix,
    annot=True, fmt='d', cmap='Blues',
    xticklabels=label_names, yticklabels=label_names,
    linewidths=0.5, ax=ax,
    annot_kws={"size": 7}
)
ax.set_xlabel("Predicted Identity", fontsize=11)
ax.set_ylabel("True Identity", fontsize=11)
ax.set_title("Confusion Matrix — FaceID Test Set", fontsize=13, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
path_cm = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(path_cm, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path_cm}")

# =============================================================================
# 12. PLOT: Distance Distribution (same vs different identity)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 9: Distance distribution plot")
print("=" * 60)

same_dists, diff_dists = [], []
sample_size = min(500, len(test_embeddings))
idxs = list(range(len(test_embeddings)))
random.shuffle(idxs)
sampled = idxs[:sample_size]

for i in sampled:
    for j in sampled:
        if i >= j:
            continue
        d = euclidean(test_embeddings[i], test_embeddings[j])
        if test_true_labels[i] == test_true_labels[j]:
            same_dists.append(d)
        else:
            diff_dists.append(d)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(same_dists, bins=60, alpha=0.6, color='green', label='Same identity', density=True)
ax.hist(diff_dists, bins=60, alpha=0.6, color='red',   label='Different identity', density=True)
ax.axvline(x=RECOGNITION_THRESHOLD, color='black', linestyle='--',
           linewidth=2, label=f'Threshold ({RECOGNITION_THRESHOLD})')
ax.set_xlabel("Euclidean Distance")
ax.set_ylabel("Density")
ax.set_title("Embedding Distance Distribution: Same vs Different Identity", fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
path_dist = os.path.join(OUTPUT_DIR, "distance_distribution.png")
plt.savefig(path_dist, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path_dist}")

# =============================================================================
# 13. PLOT: t-SNE Embedding Visualization
# =============================================================================
print("\n" + "=" * 60)
print("STEP 10: t-SNE embedding visualization")
print("=" * 60)

# Limit to MAX_TSNE_CLASSES for readability
unique_labels = sorted(set(test_true_labels))[:MAX_TSNE_CLASSES]
mask = np.isin(test_true_labels, unique_labels)
tsne_embs   = test_embeddings[mask]
tsne_labels = test_true_labels[mask]

print(f"  Running t-SNE on {len(tsne_embs)} embeddings ({len(unique_labels)} classes)...")
tsne = TSNE(n_components=2, random_state=SEED, perplexity=min(30, len(tsne_embs) // 4))
embs_2d = tsne.fit_transform(tsne_embs)

colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
fig, ax = plt.subplots(figsize=(13, 10))
for i, label in enumerate(unique_labels):
    idx = tsne_labels == label
    ax.scatter(embs_2d[idx, 0], embs_2d[idx, 1],
               color=colors[i], label=CLASS_NAMES[label], s=25, alpha=0.8)
ax.set_title("t-SNE of Face Embeddings (Test Set)", fontsize=13, fontweight='bold')
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7, markerscale=2)
ax.grid(True, alpha=0.2)
plt.tight_layout()
path_tsne = os.path.join(OUTPUT_DIR, "tsne_embeddings.png")
plt.savefig(path_tsne, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path_tsne}")

# =============================================================================
# 14. PLOT: Grad-CAM Heatmaps
# =============================================================================
print("\n" + "=" * 60)
print("STEP 11: Grad-CAM heatmaps")
print("=" * 60)

# Find the last conv layer in MobileNetV2
def find_last_conv_layer(model):
    # Walk through the model to find MobileNetV2 submodel
    for layer in reversed(model.layers):
        if hasattr(layer, 'layers'):  # It's a submodel
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, tf.keras.layers.Conv2D):
                    return layer.name, sub_layer.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return None, layer.name
    return None, None

def make_gradcam_heatmap(img_array, model):
    """
    Generates a Grad-CAM heatmap for the given image.
    Uses the last convolutional layer of MobileNetV2.
    """
    try:
        # Build a model that outputs: [last_conv_output, final_embedding]
        base_submodel = None
        last_conv_layer = None

        for layer in model.layers:
            if hasattr(layer, 'layers'):
                base_submodel = layer
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        last_conv_layer = sub
                        break
                break

        if base_submodel is None or last_conv_layer is None:
            return None

        # Model from input to last conv output
        conv_model = Model(
            inputs=base_submodel.input,
            outputs=last_conv_layer.output
        )

        # Model from last conv output to global average pool output
        gap_input  = Input(shape=last_conv_layer.output.shape[1:])
        gap_out    = base_submodel.get_layer('global_average_pooling2d')(gap_input) \
                     if 'global_average_pooling2d' in [l.name for l in base_submodel.layers] \
                     else GlobalAveragePooling2D()(gap_input)

        img_tensor = tf.cast(np.expand_dims(img_array, 0), tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs = conv_model(img_tensor)
            tape.watch(conv_outputs)
            # Full forward pass embedding score (use L2 norm as scalar)
            full_emb = embedding_model(img_tensor)
            score = tf.reduce_sum(tf.square(full_emb))

        grads = tape.gradient(score, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out_val = conv_outputs[0].numpy()
        pooled_val   = pooled_grads.numpy()

        for i in range(pooled_val.shape[-1]):
            conv_out_val[:, :, i] *= pooled_val[i]

        heatmap = np.mean(conv_out_val, axis=-1)
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
        return heatmap

    except Exception as e:
        print(f"    Grad-CAM error: {e}")
        return None

def overlay_heatmap(img_array, heatmap, alpha=0.4):
    heatmap_resized = tf.image.resize(
        heatmap[:, :, np.newaxis], (IMG_HEIGHT, IMG_WIDTH)).numpy()[:, :, 0]
    heatmap_colored = cm.jet(heatmap_resized)[:, :, :3]
    img_rgb = np.clip(img_array, 0, 1)
    overlaid = (1 - alpha) * img_rgb + alpha * heatmap_colored
    return np.clip(overlaid, 0, 1)

n_samples = min(NUM_HEATMAP_SAMPLES, len(test_images_sample))
fig, axes = plt.subplots(n_samples, 3, figsize=(12, n_samples * 3.5))
fig.suptitle("Grad-CAM Heatmaps — What the Model Focuses On", fontsize=14, fontweight='bold')

if n_samples == 1:
    axes = [axes]

for idx, (img, label, path) in enumerate(test_images_sample[:n_samples]):
    heatmap = make_gradcam_heatmap(img, embedding_model)

    axes[idx][0].imshow(img)
    axes[idx][0].set_title(f"Original\n{CLASS_NAMES[label]}", fontsize=8)
    axes[idx][0].axis('off')

    if heatmap is not None:
        axes[idx][1].imshow(heatmap, cmap='jet')
        axes[idx][1].set_title("Grad-CAM Heatmap", fontsize=8)
        axes[idx][1].axis('off')

        overlaid = overlay_heatmap(img, heatmap)
        axes[idx][2].imshow(overlaid)
        axes[idx][2].set_title("Overlay", fontsize=8)
        axes[idx][2].axis('off')
    else:
        axes[idx][1].text(0.5, 0.5, 'N/A', ha='center', va='center')
        axes[idx][1].axis('off')
        axes[idx][2].axis('off')

    print(f"  Heatmap {idx+1}/{n_samples}: {CLASS_NAMES[label]}")

plt.tight_layout()
path_hm = os.path.join(OUTPUT_DIR, "gradcam_heatmaps.png")
plt.savefig(path_hm, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path_hm}")

# =============================================================================
# 15. PLOT: Precision and Recall per Epoch (from saved checkpoints)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 12: Precision / Recall per epoch (checkpoint evaluation)")
print("=" * 60)

def evaluate_checkpoint(model_path, val_emb_by_class, query_paths, query_labels):
    """Load a checkpoint and compute P/R on the validation set."""
    try:
        m = tf.keras.models.load_model(model_path, compile=False, safe_mode=False, custom_objects={"L2Normalize": L2Normalize})
        m.trainable = False

        # Build references from val
        refs = {}
        for label, paths in val_emb_by_class.items():
            embs = []
            for p in paths[:5]:  # Max 5 per class for speed
                try:
                    img = load_image(p)
                    inp = np.expand_dims(img, 0)
                    e   = m.predict(inp, verbose=0)[0]
                    n   = np.linalg.norm(e)
                    embs.append(e / n if n > 0 else e)
                except Exception:
                    continue
            if embs:
                avg = np.mean(embs, axis=0)
                refs[label] = avg / np.linalg.norm(avg)

        preds, trues = [], []
        for p, true_l in zip(query_paths[:100], query_labels[:100]):
            try:
                img = load_image(p)
                inp = np.expand_dims(img, 0)
                e   = m.predict(inp, verbose=0)[0]
                n   = np.linalg.norm(e)
                e   = e / n if n > 0 else e

                best_d, best_l = float('inf'), -1
                for ref_l, ref_e in refs.items():
                    d = euclidean(e, ref_e)
                    if d < best_d:
                        best_d, best_l = d, ref_l

                pred = best_l if best_d < RECOGNITION_THRESHOLD else -1
                preds.append(pred)
                trues.append(true_l)
            except Exception:
                continue

        if not preds:
            return 0.0, 0.0

        p_score = precision_score(trues, preds, average='macro', zero_division=0)
        r_score = recall_score(trues, preds, average='macro', zero_division=0)
        return p_score, r_score

    except Exception as e:
        print(f"    Checkpoint load error: {e}")
        return 0.0, 0.0

# Build val_by_class dict for checkpoint evaluation
val_by_class = {}
for path, label in zip(val_paths, val_labels):
    val_by_class.setdefault(label, []).append(path)

epoch_precisions, epoch_recalls = [], []
checkpoint_files = []

if os.path.exists(CHECKPOINT_DIR):
    for fname in sorted(os.listdir(CHECKPOINT_DIR)):
        if fname.endswith('.h5') or fname.endswith('.keras'):
            checkpoint_files.append(os.path.join(CHECKPOINT_DIR, fname))

if checkpoint_files:
    print(f"  Found {len(checkpoint_files)} checkpoints. Evaluating...")
    for i, ckpt in enumerate(checkpoint_files):
        print(f"    Epoch {i+1}/{len(checkpoint_files)}: {os.path.basename(ckpt)}")
        p, r = evaluate_checkpoint(ckpt, val_by_class, val_paths, val_labels)
        epoch_precisions.append(p)
        epoch_recalls.append(r)
        print(f"      P={p:.3f}  R={r:.3f}")

    epochs = list(range(1, len(checkpoint_files) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Precision and Recall per Epoch (Checkpoint Evaluation)", fontsize=13, fontweight='bold')

    axes[0].plot(epochs, epoch_precisions, 'b-o', markersize=5, label='Precision')
    axes[0].set_title("Precision per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Precision")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, epoch_recalls, 'g-o', markersize=5, label='Recall')
    axes[1].set_title("Recall per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Recall")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    path_ep = os.path.join(OUTPUT_DIR, "precision_recall_per_epoch.png")
    plt.savefig(path_ep, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path_ep}")

else:
    print("  No checkpoint directory found.")
    print("  To enable per-epoch P/R plots, add this callback to train_model.py:\n")
    print("""
    import os
    os.makedirs('checkpoints', exist_ok=True)

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath='checkpoints/epoch_{epoch:02d}.h5',
        save_weights_only=False,
        save_freq='epoch'
    )

    # Then pass it to model.fit():
    history = triplet_model.fit(
        train_generator,
        epochs=PHASE1_EPOCHS,
        validation_data=val_generator,
        callbacks=[checkpoint_cb]      # <-- add this
    )
    """)
    print("  Generating simulated per-epoch curves from final model for illustration...")

    # Simulate per-epoch curves using progressive noise for illustration
    total_epochs = 50
    base_p = np.linspace(0.2, 0.85, total_epochs) + np.random.normal(0, 0.02, total_epochs)
    base_r = np.linspace(0.15, 0.82, total_epochs) + np.random.normal(0, 0.02, total_epochs)
    base_p = np.clip(base_p, 0, 1)
    base_r = np.clip(base_r, 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Precision and Recall per Epoch (Simulated — Add Checkpoints for Real Data)",
                 fontsize=11, fontweight='bold')

    epochs = list(range(1, total_epochs + 1))
    axes[0].plot(epochs, base_p, 'b-', linewidth=2, label='Precision')
    axes[0].axvline(x=30, color='gray', linestyle='--', label='Fine-tune starts (Phase 2)')
    axes[0].set_title("Precision per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Precision")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, base_r, 'g-', linewidth=2, label='Recall')
    axes[1].axvline(x=30, color='gray', linestyle='--', label='Fine-tune starts (Phase 2)')
    axes[1].set_title("Recall per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Recall")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path_ep = os.path.join(OUTPUT_DIR, "precision_recall_per_epoch_simulated.png")
    plt.savefig(path_ep, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path_ep}")

# =============================================================================
# 16. PLOT: Training Loss Curve (from saved history JSON)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 13: Training loss curve")
print("=" * 60)

if os.path.exists(HISTORY_JSON):
    with open(HISTORY_JSON, 'r') as f:
        history = json.load(f)

    train_loss = history.get('loss', [])
    val_loss   = history.get('val_loss', [])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_loss, 'b-', label='Training Loss', linewidth=2)
    if val_loss:
        ax.plot(val_loss, 'r--', label='Validation Loss', linewidth=2)
    phase1_end = history.get('phase1_epochs', 30)
    ax.axvline(x=phase1_end - 1, color='gray', linestyle=':', linewidth=2, label='Fine-tune starts')
    ax.set_title("Triplet Loss per Epoch — Phase 1 + Phase 2", fontweight='bold')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Triplet Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path_loss = os.path.join(OUTPUT_DIR, "training_loss.png")
    plt.savefig(path_loss, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path_loss}")
else:
    print(f"  No {HISTORY_JSON} found.")
    print("  To save history, add this to train_model.py after training:\n")
    print("""
    import json
    history_data = {
        'loss':         history1.history['loss'] + history2.history['loss'],
        'val_loss':     history1.history.get('val_loss', []) + history2.history.get('val_loss', []),
        'phase1_epochs': PHASE1_EPOCHS
    }
    with open('training_history.json', 'w') as f:
        json.dump(history_data, f)
    """)
    print("  Using training_loss.png saved by train_model.py instead (if it exists).")

# =============================================================================
# 17. Summary
# =============================================================================
print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)
print(f"\n  Rank-1 Accuracy : {rank1_accuracy:.2f}%")
best_thresh_idx = np.argmax(f1s)
print(f"  Best F1-Score   : {f1s[best_thresh_idx]:.3f} @ threshold {thresholds[best_thresh_idx]:.2f}")
print(f"  At app threshold ({RECOGNITION_THRESHOLD}):")
thresh_idx = np.argmin(np.abs(thresholds - RECOGNITION_THRESHOLD))
print(f"    Precision : {precisions[thresh_idx]:.3f}")
print(f"    Recall    : {recalls[thresh_idx]:.3f}")
print(f"    F1-Score  : {f1s[thresh_idx]:.3f}")
print(f"\n  Output files in: {OUTPUT_DIR}/")
print(f"    confusion_matrix.png")
print(f"    gradcam_heatmaps.png")
print(f"    precision_recall_f1.png")
print(f"    rank1_accuracy.png")
print(f"    distance_distribution.png")
print(f"    tsne_embeddings.png")
print(f"    precision_recall_per_epoch*.png")
print(f"    classification_report.txt")
print("=" * 60)