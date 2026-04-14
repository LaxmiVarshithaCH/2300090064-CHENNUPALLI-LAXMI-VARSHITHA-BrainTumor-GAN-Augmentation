import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

def build_classifier():

    base = MobileNetV2(
        include_top=False,
        weights='imagenet',
        input_shape=(160,160,3)   # 🔥 reduced size
    )

    for layer in base.layers[:-20]:
        layer.trainable = False

    for layer in base.layers[-20:]:
        layer.trainable = True
    inputs = layers.Input((160,160,1))

    # convert grayscale → RGB
    x = layers.Concatenate()([inputs, inputs, inputs])

    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)  # reduced size
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(4, activation='softmax')(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model