import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

X_train = np.load("data/X_train.npy")
X_test = np.load("data/X_test.npy")
y_train = np.load("data/y_train.npy", allow_pickle=True)
y_test = np.load("data/y_test.npy", allow_pickle=True)

print("✅ Data loaded successfully!")
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

X_train = X_train / 255.0
X_test = X_test / 255.0


le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

num_classes = len(np.unique(y_train_enc))
print(f"🔢 Number of classes: {num_classes}")

def build_cnn(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

model = build_cnn((128, 128, 3), num_classes)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()


datagen = ImageDataGenerator(rotation_range=15, zoom_range=0.1, horizontal_flip=True)
datagen.fit(X_train)


os.makedirs("models", exist_ok=True)
checkpoint = ModelCheckpoint("models/custom_cnn.h5", save_best_only=True, monitor="val_accuracy", mode="max")
early_stop = EarlyStopping(patience=5, restore_best_weights=True)


history = model.fit(
    datagen.flow(X_train, y_train_enc, batch_size=32),
    epochs=25,
    validation_data=(X_test, y_test_enc),
    callbacks=[checkpoint, early_stop],
    verbose=1
)

import joblib
joblib.dump(le, "models/label_encoder.pkl")


plt.figure(figsize=(10, 5))
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.savefig("models/training_accuracy.png")

print("🎉 Model training complete! Saved to models/custom_cnn.h5")
