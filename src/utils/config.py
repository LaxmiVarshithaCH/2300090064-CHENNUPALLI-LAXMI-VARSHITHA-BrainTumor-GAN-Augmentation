# GAN
LATENT_DIM = 128
NUM_CLASSES = 4
GAN_EPOCHS = 200
BATCH_SIZE = 32

# Classifier
IMG_SIZE = 224
EPOCHS_CLF = 20
LR = 1e-4

# Augmentation
NUM_SYNTHETIC = 2000
FILTER_THRESHOLD = 0.3
AUG_RATIO = 0.2

# Evaluation
FID_SAMPLES = 1000

# Classes
CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary", "Other"]