import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# ⚙️ Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.npy")
MODEL_PATH = os.path.join(MODEL_DIR, "custom_cnn.h5")

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# -------------------------------
# 🧠 Load Model & Data
# -------------------------------
print("📂 Loading model and test data...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH, allow_pickle=True)

# If labels are strings, convert them to integers (NOT one-hot)
if y_test.dtype.type is np.str_ or y_test.dtype.type is np.object_:
    label_encoder = LabelEncoder()
    y_test = label_encoder.fit_transform(y_test)
    print("🔢 Converted string labels to integer encoded format.")

print(f"✅ Loaded X_test: {X_test.shape}, y_test: {y_test.shape}")

# -------------------------------
# 📊 Evaluate Model
# -------------------------------
print("🔍 Evaluating model performance...")

loss, acc = model.evaluate(X_test, y_test, verbose=1)
print(f"\n📈 Test Accuracy: {acc * 100:.2f}%")
print(f"📉 Test Loss: {loss:.4f}")

# -------------------------------
# 📊 Detailed Metrics
# -------------------------------
print("\n📑 Generating classification report...")
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

report = classification_report(y_test, y_pred_classes, target_names=CLASS_NAMES)
print(report)

# -------------------------------
# 📊 Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
plt.figure(figsize=(8, 6))
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - Custom CNN")
plt.show()

# -------------------------------
# 💾 Save results
# -------------------------------
results_path = os.path.join(BASE_DIR, "evaluation_report.txt")
with open(results_path, "w") as f:
    f.write("Model Evaluation Report\n")
    f.write("========================\n")
    f.write(f"Test Accuracy: {acc * 100:.2f}%\n")
    f.write(f"Test Loss: {loss:.4f}\n\n")
    f.write(report)

print(f"\n📄 Evaluation report saved at: {results_path}")
