import numpy as np
import tensorflow as tf

# =========================
# GRADCAM (STABLE VERSION)
# =========================
def make_gradcam_heatmap(img_array, model):

    # Ensure tensor
    img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(img_array)

        preds = model(img_array, training=False)
        class_idx = tf.argmax(preds[0])
        class_output = preds[:, class_idx]

    # Gradient wrt input
    grads = tape.gradient(class_output, img_array)

    # Convert to heatmap
    heatmap = tf.reduce_mean(grads, axis=-1)[0]

    # Normalize
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


# =========================
# FILTER SYNTHETIC DATA
# =========================
def filter_synthetic(images, labels, model, threshold=0.3):

    filtered_images = []
    filtered_labels = []

    print("🔍 Filtering synthetic images using GradCAM...")

    for i in range(len(images)):
        img = images[i]
        label = labels[i]

        # Convert to tensor (IMPORTANT)
        input_img = tf.convert_to_tensor(
            np.expand_dims(img, axis=0),
            dtype=tf.float32
        )

        # GradCAM
        heatmap = make_gradcam_heatmap(input_img, model)

        # Normalize heatmap
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() + 1e-8)

        # Focus on strong regions
        mask = heatmap > 0.5

        if np.sum(mask) == 0:
            continue

        score = np.mean(heatmap[mask])

        # Model confidence
        pred = model.predict(input_img, verbose=0)
        confidence = np.max(pred)

        # Final filtering condition
        if score > threshold and confidence > 0.75:
            filtered_images.append(img)
            filtered_labels.append(label)

        # Optional progress print
        if i % 200 == 0:
            print(f"Processed {i}/{len(images)}")

    print(f"✅ Filtered: {len(filtered_images)} / {len(images)}")

    return np.array(filtered_images), np.array(filtered_labels)