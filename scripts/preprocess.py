import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

DRIVE_PATH = "/Users/shriprasaddj/Library/CloudStorage/GoogleDrive-shriprasaddj7@gmail.com/My Drive/ham10000"


IMG_DIR_1 = os.path.join(DRIVE_PATH, "HAM10000_images_part_1")
IMG_DIR_2 = os.path.join(DRIVE_PATH, "HAM10000_images_part_2")
CSV_PATH = os.path.join(DRIVE_PATH, "HAM10000_metadata.csv")

df = pd.read_csv(CSV_PATH)
print("✅ Metadata loaded:", df.shape)

def load_image(image_id):
    img_path_1 = os.path.join(IMG_DIR_1, f"{image_id}.jpg")
    img_path_2 = os.path.join(IMG_DIR_2, f"{image_id}.jpg")

    if os.path.exists(img_path_1):
        return cv2.imread(img_path_1)
    elif os.path.exists(img_path_2):
        return cv2.imread(img_path_2)
    else:
        return None

X, y = [], []
IMG_SIZE = 128

print("📸 Loading images...")
for i, row in tqdm(df.iterrows(), total=len(df)):
    img = load_image(row["image_id"])
    if img is not None:
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        X.append(img)
        y.append(row["dx"])

X = np.array(X)
y = np.array(y)

print(f"✅ Loaded {len(X)} images successfully!")

print("📊 Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

os.makedirs("data", exist_ok=True)
np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy", y_test)

print("🎉 Data saved in 'data/' folder successfully!")
