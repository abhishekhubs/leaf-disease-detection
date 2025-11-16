import tensorflow as tf 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2 # Using MobileNetV2 for better performance
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ------------------------------
# SETTINGS
# ------------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50     # Train less initially; fine-tuning will improve accuracy
DATASET_PATH = "dataset"

# ------------------------------
# DATA AUGMENTATION + LOAD DATA
# ------------------------------
datagen = ImageDataGenerator(
    rescale=1/255.0,
    validation_split=0.2,
    rotation_range=30,
    zoom_range=0.25,
    shear_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3]
)

train = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

num_classes = train.num_classes
print("Number of classes:", num_classes)

# ------------------------------
# BUILD MODEL
# ------------------------------
base = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# ❗ Fine-tune deeper layers (VERY IMPORTANT)
for layer in base.layers[-40:]:   # unfreeze last 40 layers
    layer.trainable = True

x = GlobalAveragePooling2D()(base.output)
x = Dropout(0.4)(x)
output = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------
# CALLBACKS
# ------------------------------
lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                               patience=3, min_lr=1e-6, verbose=1)

early = EarlyStopping(monitor='val_loss', patience=7,
                      restore_best_weights=True, verbose=1)

checkpoint = ModelCheckpoint("best_model.h5", monitor='val_accuracy',
                             save_best_only=True, verbose=1)

callbacks = [lr_reducer, early, checkpoint]

# ------------------------------
# TRAIN MODEL
# ------------------------------
history = model.fit(
    train,
    validation_data=val,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ------------------------------
# SAVE FINAL MODEL (.h5)
# ------------------------------
model.save("leaf_enhanced_model.h5")
print("Model saved as leaf_enhanced_model.h5")

# ------------------------------
# PLOT ACCURACY + LOSS
# ------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy")
plt.legend(["Train", "Validation"])

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss")
plt.legend(["Train", "Validation"])

plt.show()

# ------------------------------
# PREDICT ON VALIDATION SET
# ------------------------------
val_preds = model.predict(val)
y_pred = np.argmax(val_preds, axis=1)
y_true = val.classes

labels_list = list(train.class_indices.keys())

# ------------------------------
# CLASSIFICATION REPORT
# ------------------------------
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=labels_list))

# ------------------------------
# CONFUSION MATRIX
# ------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(16, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=labels_list,
    yticklabels=labels_list
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.show()
