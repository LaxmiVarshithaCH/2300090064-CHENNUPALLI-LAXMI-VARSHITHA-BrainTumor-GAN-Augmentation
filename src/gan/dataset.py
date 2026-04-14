import os
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 64

def gan_data_generator(base_path):
    class_names = sorted(os.listdir(base_path))

    while True:
        for label, cls in enumerate(class_names):
            cls_path = os.path.join(base_path, cls)

            for img_name in os.listdir(cls_path):
                img_path = os.path.join(cls_path, img_name)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                img = cv2.resize(img, (64,64))
                img = (img / 127.5) - 1.0

                yield img[..., np.newaxis], np.array([label], dtype=np.int32)


def get_dataset(base_path):
    dataset = tf.data.Dataset.from_generator(
        lambda: gan_data_generator(base_path),
        output_signature=(
            tf.TensorSpec(shape=(64,64,1), dtype=tf.float32),
            tf.TensorSpec(shape=(1,), dtype=tf.int32)
        )
    )

    dataset = dataset.shuffle(2000).batch(32).prefetch(1)
    return dataset