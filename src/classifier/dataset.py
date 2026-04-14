import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

IMG_SIZE = 160

def load_data(base_path):
    images = []
    labels = []

    # ✅ Only take valid folders (skips .DS_Store automatically)
    class_names = [
        d for d in sorted(os.listdir(base_path))
        if os.path.isdir(os.path.join(base_path, d))
    ]

    for label, cls in enumerate(class_names):
        cls_path = os.path.join(base_path, cls)

        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)

            # ✅ skip non-files
            if not os.path.isfile(img_path):
                continue

            # ✅ read image FIRST
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            # ✅ resize correctly (match model)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # ✅ normalize
            img = img / 255.0

            images.append(img[..., np.newaxis])
            labels.append(label)

    return np.array(images), np.array(labels)


def get_splits(base_path):
    X, y = load_data(base_path)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    return X_train, X_val, y_train, y_val