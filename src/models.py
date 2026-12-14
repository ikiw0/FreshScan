import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


class CustomCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def create_mobilenetv2(num_classes=NUM_CLASSES, pretrained=True):
    weights = (
        models.MobileNet_V2_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.mobilenet_v2(weights=weights)

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, num_classes)

    return model


def create_model(model_name):
    if model_name == "custom_cnn":
        return CustomCNN()

    if model_name == "mobilenetv2":
        return create_mobilenetv2()

    raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    import torch
    from config import DEVICE, IMAGE_SIZE

    sample = torch.randn(
        2, 3, IMAGE_SIZE, IMAGE_SIZE
    ).to(DEVICE)

    for name in ["custom_cnn", "mobilenetv2"]:
        model = create_model(name).to(DEVICE)
        model.eval()

        with torch.inference_mode():
            output = model(sample)

        print(f"{name}: {tuple(output.shape)}")