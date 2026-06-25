"""
========================================================================
                    L&T EduTech - Edge AI Course Project
========================================================================

  Title    : Casting Inspection with Data Augmentation (CNN)
  Course   : Edge AI
  Platform : L&T EduTech

  Name     : [YOUR NAME]
  Roll No  : [YOUR ROLL NUMBER]
  College  : [YOUR COLLEGE NAME]

  Dataset  : Casting Product Image Data for Quality Inspection
  Source   : https://www.kaggle.com/code/tomythoven/
             casting-inspection-with-data-augmentation-cnn/data

========================================================================

PROBLEM DESCRIPTION:
--------------------
Casting is a manufacturing process in which a liquid material is usually
poured into a mold, which contains a hollow cavity of the desired shape
and then allowed to solidify.

Casting defect detection is a process of identifying defects or
inconsistencies in casted products. There are many types of defects in
casting like blow holes, pinholes, burr, shrinkage defects, mold material
defects, pouring metal defects, metallurgical defects, etc.

The goal of casting defects detection is to ensure that the final product
meets quality standards and is free of defects that could compromise its
strength or function.

REQUIREMENT SPECIFICATION:
--------------------------
1. Use the casting images (dataset attached) on casting manufacturing
   dataset consisting of defect and non-defect images.
2. Develop an appropriate CNN model to classify defects and good castings
   based on the given dataset using preprocessing techniques such as
   data augmentation, dimensionality reduction, etc.
3. Compute accuracy of the developed model and test the model with test data.

JUDGING METRICS:
----------------
- Casting Defect Classification:
  - Precision
  - Recall
  - Accuracy
  - F1-Score
  - Confusion Matrix
  - ROC Comparison Chart
"""


# ============================================================================
# SECTION 1: IMPORTING REQUIRED LIBRARIES
# ============================================================================
# We import all the necessary Python libraries for:
#   - Deep Learning (TensorFlow/Keras) - to build and train the CNN model
#   - Data Processing (NumPy) - for numerical operations on arrays
#   - Visualization (Matplotlib, Seaborn) - to plot graphs and charts
#   - Evaluation (scikit-learn) - to compute classification metrics
#   - Image Handling (PIL/Pillow) - to load and display images
#   - File Operations (os, shutil) - for dataset management

import os
import sys
import shutil

# Fix Windows console encoding (cp1252 cannot display Unicode characters)
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import warnings
import random

warnings.filterwarnings('ignore')

# TensorFlow and Keras - Deep Learning Framework
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,             # 2D Convolution Layer
    MaxPooling2D,       # Max Pooling for down-sampling
    Flatten,            # Flatten feature maps to 1D
    Dense,              # Fully connected layer
    Dropout,            # Regularization to prevent overfitting
    BatchNormalization  # Normalize activations for stable training
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# scikit-learn - For computing evaluation metrics
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_fscore_support,
    accuracy_score
)

print("=" * 70)
print("   L&T EduTech - Edge AI Course Project")
print("   Casting Inspection with Data Augmentation (CNN)")
print("=" * 70)
print(f"\n   TensorFlow Version : {tf.__version__}")
print(f"   Python Version     : {sys.version.split()[0]}")
print(f"   GPU Available      : {len(tf.config.list_physical_devices('GPU')) > 0}")


# ============================================================================
# SECTION 2: CONFIGURATION & HYPERPARAMETERS
# ============================================================================
# These are the key settings that control how our model is built and trained.
# Hyperparameters are chosen based on standard practices for image
# classification tasks on casting inspection datasets.

IMG_HEIGHT     = 300       # Image height (resized from 512 to 300)
IMG_WIDTH      = 300       # Image width (resized from 512 to 300)
BATCH_SIZE     = 32        # Number of images processed in each training step
EPOCHS         = 25        # Maximum number of training epochs
LEARNING_RATE  = 0.001     # Adam optimizer learning rate
COLOR_MODE     = 'grayscale'  # Casting images are grayscale (single channel)
INPUT_CHANNELS = 1         # 1 channel for grayscale images
TEST_SPLIT     = 0.2       # 20% of data reserved for testing

# ------- Directory Paths -------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'casting_512x512')   # Raw dataset folder
TRAIN_DIR   = os.path.join(BASE_DIR, 'casting_data', 'train')
TEST_DIR    = os.path.join(BASE_DIR, 'casting_data', 'test')
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')

# Create output directory for saving plots and models
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\n   Raw Dataset Path   : {DATA_DIR}")
print(f"   Training Data Path : {TRAIN_DIR}")
print(f"   Testing Data Path  : {TEST_DIR}")
print(f"   Output Directory   : {OUTPUT_DIR}")
print(f"   Image Size         : {IMG_HEIGHT}x{IMG_WIDTH}")
print(f"   Batch Size         : {BATCH_SIZE}")
print(f"   Epochs             : {EPOCHS}")
print(f"   Test Split Ratio   : {TEST_SPLIT}")

# Verify dataset exists
if not os.path.exists(DATA_DIR):
    print("\n" + "!" * 70)
    print("   ERROR: Dataset not found!")
    print(f"   Expected path: {DATA_DIR}")
    print("\n   Please download the dataset from:")
    print("   https://www.kaggle.com/code/tomythoven/"
          "casting-inspection-with-data-augmentation-cnn/data")
    print("!" * 70)
    sys.exit(1)


# ============================================================================
# SECTION 3: DATASET PREPARATION - TRAIN/TEST SPLIT
# ============================================================================
# The downloaded dataset has all images in a single folder:
#   casting_512x512/
#   |-- def_front/   <- All defective images
#   +-- ok_front/    <- All OK images
#
# We need to split this into separate train and test folders for proper
# model evaluation. We use an 80/20 split ratio.
# This mimics the original Kaggle dataset structure.

print("\n" + "=" * 70)
print("   SECTION 3: DATASET PREPARATION - TRAIN/TEST SPLIT")
print("=" * 70)

def create_train_test_split(source_dir, train_dir, test_dir, test_ratio=0.2):
    """
    Split the dataset into training and testing sets.

    This function takes the raw dataset (all images in one folder) and
    creates a proper train/test directory structure needed by Keras
    ImageDataGenerator.

    Parameters:
        source_dir (str): Path to raw dataset (casting_512x512/)
        train_dir (str):  Path to create training directory
        test_dir (str):   Path to create testing directory
        test_ratio (float): Fraction of data to use for testing (default 0.2)

    Directory structure created:
        casting_data/
        |-- train/
        |   |-- def_front/
        |   +-- ok_front/
        +-- test/
            |-- def_front/
            +-- ok_front/
    """
    # Check if split already exists (skip if already done)
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        train_count = sum(
            len(os.listdir(os.path.join(train_dir, d)))
            for d in os.listdir(train_dir)
            if os.path.isdir(os.path.join(train_dir, d))
        )
        if train_count > 0:
            print("\n   Train/Test split already exists. Skipping...")
            return

    print(f"\n   Splitting dataset with {int((1-test_ratio)*100)}% train "
          f"/ {int(test_ratio*100)}% test ratio...")

    # Process each class
    classes = [d for d in os.listdir(source_dir)
               if os.path.isdir(os.path.join(source_dir, d))]

    for class_name in classes:
        # Create directories
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

        # Get all image files
        class_path = os.path.join(source_dir, class_name)
        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
        ]

        # Shuffle for random split
        random.seed(42)  # Fixed seed for reproducibility
        random.shuffle(images)

        # Split point
        split_idx = int(len(images) * (1 - test_ratio))
        train_images = images[:split_idx]
        test_images = images[split_idx:]

        # Copy images to train directory
        for img in train_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(train_dir, class_name, img)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

        # Copy images to test directory
        for img in test_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(test_dir, class_name, img)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

        label = "Defective" if 'def' in class_name else "OK (Good)"
        print(f"   {class_name} ({label}):")
        print(f"     Total: {len(images)} → "
              f"Train: {len(train_images)} | Test: {len(test_images)}")

# Perform the split
create_train_test_split(DATA_DIR, TRAIN_DIR, TEST_DIR, TEST_SPLIT)

print("\n   ✓ Dataset split complete!")


# ============================================================================
# SECTION 4: DATA EXPLORATION & VISUALIZATION
# ============================================================================
# Before building the model, we first explore the dataset to understand:
#   - How many images are in each class (defective vs ok)
#   - The visual appearance of casting images
#   - Whether the dataset is balanced or imbalanced

print("\n" + "=" * 70)
print("   SECTION 4: DATA EXPLORATION")
print("=" * 70)

def count_images_in_directory(directory):
    """
    Count the number of images in each class subdirectory.

    Parameters:
        directory (str): Path to the parent directory (train/ or test/)

    Returns:
        dict: Dictionary mapping class names to image counts
    """
    counts = {}
    for class_name in sorted(os.listdir(directory)):
        class_path = os.path.join(directory, class_name)
        if os.path.isdir(class_path):
            image_files = [
                f for f in os.listdir(class_path)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
            ]
            counts[class_name] = len(image_files)
    return counts


# Count images in training and test sets
train_counts = count_images_in_directory(TRAIN_DIR)
test_counts = count_images_in_directory(TEST_DIR)

print("\n   --- Training Set ---")
total_train = 0
for cls, count in train_counts.items():
    label = "Defective" if 'def' in cls else "OK (Good)"
    print(f"   {cls} ({label}): {count} images")
    total_train += count
print(f"   Total Training Images: {total_train}")

print("\n   --- Test Set ---")
total_test = 0
for cls, count in test_counts.items():
    label = "Defective" if 'def' in cls else "OK (Good)"
    print(f"   {cls} ({label}): {count} images")
    total_test += count
print(f"   Total Test Images: {total_test}")

print(f"\n   Grand Total: {total_train + total_test} images")


# ---- Plot 1: Class Distribution Bar Chart ----
print("\n   Generating class distribution plot...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Dataset Class Distribution', fontsize=16, fontweight='bold', y=1.02)

# Training set distribution
colors = ['#e74c3c', '#2ecc71']  # Red for defective, Green for OK
bars1 = axes[0].bar(
    list(train_counts.keys()), list(train_counts.values()),
    color=colors, edgecolor='black', linewidth=0.8
)
axes[0].set_title('Training Set', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Number of Images', fontsize=12)
axes[0].set_xlabel('Class', fontsize=12)
for bar, count in zip(bars1, train_counts.values()):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2., bar.get_height() + 5,
        str(count), ha='center', va='bottom', fontweight='bold', fontsize=12
    )

# Test set distribution
bars2 = axes[1].bar(
    list(test_counts.keys()), list(test_counts.values()),
    color=colors, edgecolor='black', linewidth=0.8
)
axes[1].set_title('Test Set', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Number of Images', fontsize=12)
axes[1].set_xlabel('Class', fontsize=12)
for bar, count in zip(bars2, test_counts.values()):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2., bar.get_height() + 2,
        str(count), ha='center', va='bottom', fontweight='bold', fontsize=12
    )

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '1_class_distribution.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 1_class_distribution.png")


# ---- Plot 2: Sample Images from Both Classes ----
print("   Generating sample images plot...")

def display_sample_images(directory, n_samples=5):
    """
    Display sample images from each class (defective and ok).
    This helps us visually understand what the model needs to learn.
    """
    classes = sorted([
        d for d in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, d))
    ])

    fig, axes = plt.subplots(len(classes), n_samples, figsize=(15, 7))
    fig.suptitle('Sample Casting Images from Training Set',
                 fontsize=16, fontweight='bold', y=1.02)

    # Ensure axes is always 2D even with a single class
    axes = np.atleast_2d(axes)

    for i, cls in enumerate(classes):
        class_path = os.path.join(directory, cls)
        all_images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        # Pick random samples for variety
        sample_images = random.sample(all_images, min(n_samples, len(all_images)))

        for j, img_name in enumerate(sample_images):
            img = Image.open(os.path.join(class_path, img_name))
            ax = axes[i][j]
            ax.imshow(img, cmap='gray')
            ax.axis('off')

            if j == 0:
                label = "DEFECTIVE" if 'def' in cls else "OK (Good)"
                color = '#e74c3c' if 'def' in cls else '#2ecc71'
                ax.set_ylabel(label, fontsize=12, fontweight='bold',
                            rotation=0, labelpad=80, va='center', color=color)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '2_sample_images.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("   [SAVED] 2_sample_images.png")

display_sample_images(TRAIN_DIR)


# ============================================================================
# SECTION 5: DATA PREPROCESSING & AUGMENTATION
# ============================================================================
# Data Augmentation is a technique to artificially increase the size and
# diversity of the training dataset by applying random transformations to
# the images. This helps the model:
#   - Generalize better to unseen data
#   - Avoid overfitting to the training set
#   - Become invariant to rotation, position, and scale of defects
#
# Preprocessing includes:
#   - Rescaling pixel values from [0, 255] to [0, 1] (normalization)
#   - Resizing from 512x512 to 300x300 (dimensionality reduction)
#   - Grayscale conversion (1 channel instead of 3)

print("\n" + "=" * 70)
print("   SECTION 5: DATA PREPROCESSING & AUGMENTATION")
print("=" * 70)

# Training Data Generator - WITH data augmentation
# These augmentation parameters simulate real-world variations in how
# casting images might be captured (different angles, zoom levels, etc.)
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,          # Normalize pixel values to [0, 1]
    rotation_range=40,             # Randomly rotate images up to 40 degrees
    width_shift_range=0.2,         # Shift image horizontally by up to 20%
    height_shift_range=0.2,        # Shift image vertically by up to 20%
    shear_range=0.2,               # Apply shear transformation
    zoom_range=0.2,                # Random zoom in/out by up to 20%
    horizontal_flip=True,          # Randomly flip images horizontally
    fill_mode='nearest'            # Fill new pixels using nearest neighbor
)

# Test Data Generator - NO augmentation (only rescaling)
# We do NOT augment test data because we want to evaluate the model
# on the original, unmodified test images for fair assessment.
test_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0    # Only normalize, no augmentation
)

print("\n   Data Augmentation Parameters Applied:")
print("   ┌──────────────────────┬──────────────┐")
print("   │ Parameter            │ Value        │")
print("   ├──────────────────────┼──────────────┤")
print("   │ Rescaling            │ 1/255        │")
print("   │ Rotation Range       │ 40°          │")
print("   │ Width Shift Range    │ 0.2 (20%)    │")
print("   │ Height Shift Range   │ 0.2 (20%)    │")
print("   │ Shear Range          │ 0.2          │")
print("   │ Zoom Range           │ 0.2 (20%)    │")
print("   │ Horizontal Flip      │ True         │")
print("   │ Fill Mode            │ nearest      │")
print("   └──────────────────────┴──────────────┘")

print("\n   Preprocessing Applied:")
print("   • Image resized from 512x512 → 300x300 (dimensionality reduction)")
print("   • Converted to grayscale (1 channel)")
print("   • Pixel values normalized to [0, 1] range")

# Load training images using the augmented generator
print("\n   Loading training data with augmentation...")
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),   # Resize 512→300
    batch_size=BATCH_SIZE,
    class_mode='binary',       # Binary classification (defective/ok)
    color_mode=COLOR_MODE,     # Grayscale images
    shuffle=True,
    seed=42
)

# Load test images (without augmentation)
print("   Loading test data (rescaling only)...")
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode=COLOR_MODE,
    shuffle=False    # Keep order for accurate metric computation
)

print(f"\n   Class Mapping      : {train_generator.class_indices}")
print(f"   Training Samples   : {train_generator.samples}")
print(f"   Test Samples       : {test_generator.samples}")
print(f"   Image Dimensions   : {IMG_HEIGHT} x {IMG_WIDTH} x {INPUT_CHANNELS}")


# ---- Plot 3: Visualize Augmented Training Images ----
print("\n   Generating augmented samples visualization...")

fig, axes = plt.subplots(2, 5, figsize=(18, 7))
fig.suptitle('Data Augmentation — Augmented Training Samples',
             fontsize=16, fontweight='bold', y=1.02)

batch_images, batch_labels = next(train_generator)
class_labels_list = list(train_generator.class_indices.keys())

for i, ax in enumerate(axes.flatten()):
    if i < len(batch_images):
        # Display the augmented image
        ax.imshow(batch_images[i].squeeze(), cmap='gray')

        # Label with class name
        class_idx = int(batch_labels[i])
        label_name = class_labels_list[class_idx]
        display_label = "DEFECTIVE" if 'def' in label_name else "OK (Good)"
        color = '#e74c3c' if 'def' in label_name else '#2ecc71'

        ax.set_title(display_label, fontsize=11, fontweight='bold', color=color)
        ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '3_augmented_samples.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 3_augmented_samples.png")


# ============================================================================
# SECTION 6: CNN MODEL ARCHITECTURE
# ============================================================================
# We build a Convolutional Neural Network (CNN) for binary image classification.
#
# Architecture Overview:
# ┌───────────────────────────────────────────────────────────────────┐
# │ Input: 300 x 300 x 1 (Grayscale Image)                          │
# ├───────────────────────────────────────────────────────────────────┤
# │ Block 1: Conv2D(32, 3x3) → BatchNorm → MaxPool(2x2)            │
# │ Block 2: Conv2D(64, 3x3) → BatchNorm → MaxPool(2x2)            │
# │ Block 3: Conv2D(128, 3x3) → BatchNorm → MaxPool(2x2)           │
# │ Block 4: Conv2D(128, 3x3) → BatchNorm → MaxPool(2x2)           │
# ├───────────────────────────────────────────────────────────────────┤
# │ Flatten → Dense(512, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)  │
# └───────────────────────────────────────────────────────────────────┘
#
# Key Design Decisions:
#   - 4 convolutional blocks to progressively extract features
#     (edges → textures → patterns → defect-specific features)
#   - BatchNormalization for training stability and faster convergence
#   - Dropout (50%) to prevent overfitting
#   - Sigmoid activation for binary output (defective=0, ok=1)
#   - Input resized from 512x512 to 300x300 for dimensionality reduction

print("\n" + "=" * 70)
print("   SECTION 6: CNN MODEL ARCHITECTURE")
print("=" * 70)

model = Sequential([
    # ---- Convolutional Block 1 ----
    # Extracts low-level features (edges, textures)
    Conv2D(32, (3, 3), activation='relu', padding='same',
           input_shape=(IMG_HEIGHT, IMG_WIDTH, INPUT_CHANNELS)),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # ---- Convolutional Block 2 ----
    # Extracts mid-level features (patterns, shapes)
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # ---- Convolutional Block 3 ----
    # Extracts higher-level features (defect patterns)
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # ---- Convolutional Block 4 ----
    # Extracts complex feature combinations for classification
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # ---- Classification Head ----
    Flatten(),                       # Convert 2D feature maps to 1D vector
    Dense(512, activation='relu'),   # Fully connected layer
    Dropout(0.5),                    # 50% dropout for regularization
    Dense(1, activation='sigmoid')   # Output: probability of being OK
])

# Compile the model
# - Adam optimizer: Adaptive learning rate, works well for image tasks
# - Binary crossentropy: Standard loss for binary classification
# - Accuracy: Primary metric to monitor during training
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Print model architecture summary
print("\n   Model Architecture Summary:")
print("   " + "-" * 65)
model.summary()

total_params = model.count_params()
print(f"\n   Total Trainable Parameters: {total_params:,}")


# ============================================================================
# SECTION 7: MODEL TRAINING
# ============================================================================
# We train the model using the augmented training data and validate against
# the test data. Two callbacks are used:
#   - EarlyStopping: Stops training if validation loss doesn't improve for
#     5 consecutive epochs, prevents overfitting
#   - ReduceLROnPlateau: Reduces learning rate by factor of 0.2 if validation
#     loss plateaus for 3 epochs, helps fine-tune the model

print("\n" + "=" * 70)
print("   SECTION 7: MODEL TRAINING")
print("=" * 70)

# Define callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',           # Watch validation loss
    patience=5,                   # Wait 5 epochs before stopping
    restore_best_weights=True,    # Restore weights from best epoch
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',           # Watch validation loss
    factor=0.2,                   # Reduce LR by 5x
    patience=3,                   # Wait 3 epochs before reducing
    min_lr=1e-6,                  # Minimum learning rate
    verbose=1
)

# Train the model
print(f"\n   Starting training for {EPOCHS} epochs...")
print(f"   Batch Size       : {BATCH_SIZE}")
print(f"   Steps per Epoch  : {train_generator.samples // BATCH_SIZE}")
print(f"   Validation Steps : {test_generator.samples // BATCH_SIZE}")
print("   " + "-" * 50)

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

actual_epochs = len(history.history['accuracy'])
print(f"\n   Training completed in {actual_epochs} epochs!")
print(f"   Best Training Accuracy   : {max(history.history['accuracy'])*100:.2f}%")
print(f"   Best Validation Accuracy : {max(history.history['val_accuracy'])*100:.2f}%")


# ---- Plot 4: Training History (Accuracy & Loss Curves) ----
print("\n   Generating training history plots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Model Training History', fontsize=16, fontweight='bold')

# Accuracy plot
axes[0].plot(history.history['accuracy'], label='Training Accuracy',
             color='#3498db', linewidth=2, marker='o', markersize=4)
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy',
             color='#e74c3c', linewidth=2, marker='s', markersize=4)
axes[0].set_title('Accuracy Over Epochs', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].legend(fontsize=11, loc='lower right')
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(history.history['loss'], label='Training Loss',
             color='#3498db', linewidth=2, marker='o', markersize=4)
axes[1].plot(history.history['val_loss'], label='Validation Loss',
             color='#e74c3c', linewidth=2, marker='s', markersize=4)
axes[1].set_title('Loss Over Epochs', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Loss', fontsize=12)
axes[1].legend(fontsize=11, loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4_training_history.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 4_training_history.png")


# ============================================================================
# SECTION 8: MODEL EVALUATION — ALL JUDGING METRICS
# ============================================================================
# This section computes ALL the required judging metrics:
#   1. Accuracy
#   2. Precision
#   3. Recall
#   4. F1-Score
#   5. Confusion Matrix
#   6. ROC Comparison Chart (with AUC)

print("\n" + "=" * 70)
print("   SECTION 8: MODEL EVALUATION — JUDGING METRICS")
print("=" * 70)


# ---- 8.1: Generate Predictions ----
print("\n   Generating predictions on test set...")
test_generator.reset()

# Get prediction probabilities
y_pred_probs = model.predict(test_generator, verbose=1).flatten()

# Convert probabilities to binary class labels (threshold = 0.5)
y_pred = (y_pred_probs > 0.5).astype(int)

# Get true labels from the test generator
y_true = test_generator.classes

# Get class label names
class_labels = list(test_generator.class_indices.keys())

print(f"   Total test samples  : {len(y_true)}")
print(f"   Predictions made    : {len(y_pred)}")


# ---- 8.2: ACCURACY ----
test_accuracy = accuracy_score(y_true, y_pred)
print(f"\n   {'=' * 50}")
print(f"   ★ TEST ACCURACY: {test_accuracy * 100:.2f}%")
print(f"   {'=' * 50}")


# ---- 8.3: CLASSIFICATION REPORT (Precision, Recall, F1-Score) ----
print("\n   --- Classification Report ---")
report = classification_report(y_true, y_pred, target_names=class_labels)
print(report)

# Extract weighted-average metrics
precision, recall, f1, support = precision_recall_fscore_support(
    y_true, y_pred, average='weighted'
)

print(f"   Weighted Average Metrics:")
print(f"   ┌──────────────┬──────────┐")
print(f"   │ Metric       │ Score    │")
print(f"   ├──────────────┼──────────┤")
print(f"   │ Accuracy     │ {test_accuracy:.4f}   │")
print(f"   │ Precision    │ {precision:.4f}   │")
print(f"   │ Recall       │ {recall:.4f}   │")
print(f"   │ F1-Score     │ {f1:.4f}   │")
print(f"   └──────────────┴──────────┘")


# ---- 8.4: CONFUSION MATRIX ----
# The confusion matrix shows:
#   - True Positives (correctly predicted defective)
#   - True Negatives (correctly predicted OK)
#   - False Positives (OK predicted as defective — Type I error)
#   - False Negatives (defective predicted as OK — Type II error, dangerous!)
print("\n   --- Confusion Matrix ---")
cm = confusion_matrix(y_true, y_pred)
print(f"   {cm}")

# ---- Plot 5: Confusion Matrix Heatmap ----
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_labels,
    yticklabels=class_labels,
    annot_kws={'size': 18, 'fontweight': 'bold'},
    linewidths=2, linecolor='white',
    square=True
)
ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Predicted Label', fontsize=13, labelpad=10)
ax.set_ylabel('True Label', fontsize=13, labelpad=10)

# Add accuracy annotation below
ax.text(0.5, -0.12,
        f'Overall Accuracy: {test_accuracy * 100:.2f}%',
        transform=ax.transAxes, ha='center', fontsize=13,
        fontweight='bold', color='#2c3e50',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#ecf0f1', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '5_confusion_matrix.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 5_confusion_matrix.png")


# ---- 8.5: ROC CURVE (Receiver Operating Characteristic) ----
# The ROC curve plots True Positive Rate vs False Positive Rate at
# various classification thresholds. AUC (Area Under Curve) summarizes
# the overall discriminative ability of the model.
#   - AUC = 1.0 → Perfect classifier
#   - AUC = 0.5 → Random classifier (no better than coin flip)
print("\n   --- ROC Curve ---")
fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
roc_auc = auc(fpr, tpr)
print(f"   AUC Score: {roc_auc:.4f}")

# ---- Plot 6: ROC Curve ----
fig, ax = plt.subplots(figsize=(8, 7))

# Plot ROC curve
ax.plot(fpr, tpr, color='#e74c3c', linewidth=2.5,
        label=f'CNN Model (AUC = {roc_auc:.4f})')

# Plot diagonal (random classifier baseline)
ax.plot([0, 1], [0, 1], color='#95a5a6', linewidth=1.5,
        linestyle='--', label='Random Classifier (AUC = 0.5)')

# Fill area under ROC curve
ax.fill_between(fpr, tpr, alpha=0.15, color='#e74c3c')

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate (FPR)', fontsize=13)
ax.set_ylabel('True Positive Rate (TPR)', fontsize=13)
ax.set_title('ROC Curve — Casting Defect Classification',
             fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=12,
          frameon=True, fancybox=True, shadow=True)
ax.grid(True, alpha=0.3)

# Add AUC annotation
ax.text(0.55, 0.35,
        f'AUC = {roc_auc:.4f}',
        fontsize=16, fontweight='bold', color='#e74c3c',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                  edgecolor='#e74c3c', alpha=0.9))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '6_roc_curve.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 6_roc_curve.png")


# ---- 8.6: PRECISION, RECALL, F1-SCORE COMPARISON CHART ----
# This bar chart compares precision, recall, and F1-score for each class
# side by side, making it easy to identify class-level performance.
print("\n   --- Metrics Comparison Chart ---")

precision_per_class, recall_per_class, f1_per_class, _ = \
    precision_recall_fscore_support(y_true, y_pred, average=None)

# Print per-class metrics
for i, cls in enumerate(class_labels):
    print(f"   {cls}:")
    print(f"     Precision = {precision_per_class[i]:.4f}")
    print(f"     Recall    = {recall_per_class[i]:.4f}")
    print(f"     F1-Score  = {f1_per_class[i]:.4f}")

# ---- Plot 7: Metrics Comparison Bar Chart ----
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(class_labels))
width = 0.25

bars1 = ax.bar(x - width, precision_per_class, width, label='Precision',
               color='#3498db', edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x, recall_per_class, width, label='Recall',
               color='#2ecc71', edgecolor='black', linewidth=0.5)
bars3 = ax.bar(x + width, f1_per_class, width, label='F1-Score',
               color='#e74c3c', edgecolor='black', linewidth=0.5)

ax.set_xlabel('Class', fontsize=13)
ax.set_ylabel('Score', fontsize=13)
ax.set_title('Precision, Recall & F1-Score — Per Class Comparison',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(class_labels, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim([0, 1.15])
ax.grid(True, axis='y', alpha=0.3)

# Add value labels on top of each bar
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '7_metrics_comparison.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 7_metrics_comparison.png")


# ============================================================================
# SECTION 9: SAMPLE PREDICTIONS ON TEST DATA
# ============================================================================
# Visualize the model's predictions on actual test images to qualitatively
# assess performance. Correct predictions are marked in GREEN with a check,
# incorrect predictions are marked in RED with an X.

print("\n" + "=" * 70)
print("   SECTION 9: SAMPLE PREDICTIONS ON TEST DATA")
print("=" * 70)

# Get a batch of test images
test_generator.reset()
sample_images, sample_labels = next(test_generator)

# Generate predictions
sample_preds = model.predict(sample_images, verbose=0).flatten()
sample_pred_classes = (sample_preds > 0.5).astype(int)

# ---- Plot 8: Sample Predictions Grid ----
n_display = min(12, len(sample_images))
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
fig.suptitle('Sample Predictions on Test Data',
             fontsize=18, fontweight='bold', y=1.02)

for i, ax in enumerate(axes.flatten()):
    if i < n_display:
        # Display image
        ax.imshow(sample_images[i].squeeze(), cmap='gray')

        # Get labels
        true_cls = class_labels[int(sample_labels[i])]
        pred_cls = class_labels[sample_pred_classes[i]]
        confidence = sample_preds[i] if sample_pred_classes[i] == 1 \
            else 1 - sample_preds[i]

        # Check if prediction is correct
        is_correct = (true_cls == pred_cls)
        color = '#2ecc71' if is_correct else '#e74c3c'
        symbol = 'CORRECT' if is_correct else 'WRONG'

        # Format display label
        true_display = "DEF" if 'def' in true_cls else "OK"
        pred_display = "DEF" if 'def' in pred_cls else "OK"

        ax.set_title(
            f'[{symbol}] Pred: {pred_display}\nTrue: {true_display} '
            f'| Conf: {confidence:.1%}',
            fontsize=9, fontweight='bold', color=color
        )
        ax.axis('off')
    else:
        ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '8_sample_predictions.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] 8_sample_predictions.png")


# ============================================================================
# SECTION 10: SAVE TRAINED MODEL
# ============================================================================
# Save the trained model so it can be loaded later for inference or
# deployment on edge devices.

print("\n" + "=" * 70)
print("   SECTION 10: SAVE TRAINED MODEL")
print("=" * 70)

# Save in HDF5 format (.h5)
model_h5_path = os.path.join(OUTPUT_DIR, 'casting_inspection_cnn.h5')
model.save(model_h5_path)
print(f"\n   [SAVED] Model (H5)   : {model_h5_path}")

# Save in Keras format (.keras)
model_keras_path = os.path.join(OUTPUT_DIR, 'casting_inspection_cnn.keras')
model.save(model_keras_path)
print(f"   [SAVED] Model (Keras): {model_keras_path}")

model_size_mb = os.path.getsize(model_h5_path) / (1024 * 1024)
print(f"   Model Size           : {model_size_mb:.2f} MB")


# ============================================================================
# SECTION 11: FINAL RESULTS SUMMARY
# ============================================================================

print("\n" + "=" * 70)
print("   SECTION 11: FINAL RESULTS SUMMARY")
print("=" * 70)

print(f"""
   ================================================================
   |     CASTING INSPECTION CNN — FINAL RESULTS                    |
   ================================================================
   |                                                                |
   |  Accuracy     :  {test_accuracy * 100:>7.2f}%                             |
   |  Precision    :  {precision:>7.4f}                               |
   |  Recall       :  {recall:>7.4f}                               |
   |  F1-Score     :  {f1:>7.4f}                               |
   |  AUC-ROC      :  {roc_auc:>7.4f}                               |
   |                                                                |
   |  Training Epochs Completed : {actual_epochs:>3d}                         |
   |  Model File Size           : {model_size_mb:>6.2f} MB                   |
   |                                                                |
   |  Dataset:                                                      |
   |    Training Images : {total_train:>5d}                                  |
   |    Test Images     : {total_test:>5d}                                  |
   |                                                                |
   |  Generated Output Files:                                       |
   |    1. 1_class_distribution.png                                 |
   |    2. 2_sample_images.png                                      |
   |    3. 3_augmented_samples.png                                  |
   |    4. 4_training_history.png                                   |
   |    5. 5_confusion_matrix.png                                   |
   |    6. 6_roc_curve.png                                          |
   |    7. 7_metrics_comparison.png                                 |
   |    8. 8_sample_predictions.png                                 |
   |    9. casting_inspection_cnn.h5                                |
   |   10. casting_inspection_cnn.keras                             |
   ================================================================

   Dataset Source:
   https://www.kaggle.com/code/tomythoven/casting-inspection-with-data-augmentation-cnn/data

   PROJECT COMPLETE — All judging metrics computed successfully!
""")

print("=" * 70)
print("   L&T EduTech — Edge AI Course Project — COMPLETE")
print("=" * 70)
