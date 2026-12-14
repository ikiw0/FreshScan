import sys
from pathlib import Path
from io import BytesIO

import torch
import torch.nn.functional as F

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD
)

from models import create_mobilenetv2


CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "mobilenetv2_best.pth"
)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

CONFIDENCE_THRESHOLD = 60.0
MAX_FILE_SIZE = 10 * 1024 * 1024

app = FastAPI(title="FreshScan API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


PRODUCT_NAMES = {
    "apples": "Apple",
    "banana": "Banana",
    "bittergroud": "Bitter Gourd",
    "capsicum": "Capsicum",
    "cucumber": "Cucumber",
    "okra": "Okra",
    "oranges": "Orange",
    "potato": "Potato",
    "tomato": "Tomato"
}


def parse_class_name(class_name):
    if class_name.startswith("fresh"):
        freshness = "Fresh"
        product_key = class_name[len("fresh"):]

    elif class_name.startswith("rotten"):
        freshness = "Rotten"
        product_key = class_name[len("rotten"):]

    else:
        raise ValueError(f"Unknown class: {class_name}")

    product_name = PRODUCT_NAMES.get(
        product_key,
        product_key.capitalize()
    )

    return product_name, freshness


if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {CHECKPOINT_PATH}"
    )

model = create_mobilenetv2(
    num_classes=len(CLASS_NAMES),
    pretrained=False
)

state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print(f"FreshScan model loaded successfully on {DEVICE}")


@app.get("/")
def home():
    return {
        "message": "FreshScan API is running.",
        "device": str(DEVICE)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    try:
        image_bytes = await file.read()

        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail="Image size exceeds 10 MB."
            )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image_tensor = preprocess(image).unsqueeze(0)
        image_tensor = image_tensor.to(DEVICE)

        with torch.inference_mode():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)

            confidence, predicted_index = torch.max(
                probabilities,
                dim=1
            )

        class_name = CLASS_NAMES[predicted_index.item()]

        product_name, freshness = parse_class_name(class_name)

        confidence_score = round(
            confidence.item() * 100,
            2
        )

        if confidence_score < CONFIDENCE_THRESHOLD:
            return {
                "valid": False,
                "message": (
                    "Invalid image. Please upload a supported "
                    "fruit or vegetable."
                )
            }

        prediction_message = (
            f"This {product_name.lower()} is classified as "
            f"{freshness.lower()} with a confidence score of "
            f"{confidence_score}%."
        )

        return {
            "valid": True,
            "product_name": product_name,
            "freshness": freshness,
            "confidence": confidence_score,
            "prediction": prediction_message
        }

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    except HTTPException:
        raise

    except Exception as error:
        print(f"Prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while analyzing the image."
        )