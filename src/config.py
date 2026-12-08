from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset_clean"
MODEL_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPH_DIR = RESULTS_DIR / "graphs"
METRICS_DIR = RESULTS_DIR / "metrics"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrix"

CLASS_NAMES = [
    "freshapples", "freshbanana", "freshbittergroud",
    "freshcapsicum", "freshcucumber", "freshokra",
    "freshoranges", "freshpotato", "freshtomato",
    "rottenapples", "rottenbanana", "rottenbittergroud",
    "rottencapsicum", "rottencucumber", "rottenokra",
    "rottenoranges", "rottenpotato", "rottentomato"
]
NUM_CLASSES = len(CLASS_NAMES)

IMAGE_SIZE = 224
BATCH_SIZE = 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EPOCHS = 30
SEED = 42
CUSTOM_LEARNING_RATE = 0.001
MOBILENET_LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

EXPERIMENTS = {
    "baseline": {
        "model": "custom_cnn",
        "augmentation": False,
        "learning_rate": CUSTOM_LEARNING_RATE
    },
    "augmentation": {
        "model": "custom_cnn",
        "augmentation": True,
        "learning_rate": CUSTOM_LEARNING_RATE
    },
    "mobilenetv2": {
        "model": "mobilenetv2",
        "augmentation": True,
        "learning_rate": MOBILENET_LEARNING_RATE
    }
}

SAVE_EVERY_EPOCH = True
AUTO_RESUME = True

for directory in [MODEL_DIR, CHECKPOINT_DIR, GRAPH_DIR, METRICS_DIR, CONFUSION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Classes: {NUM_CLASSES}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Experiments: {', '.join(EXPERIMENTS)}")
