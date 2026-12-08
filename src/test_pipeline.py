import torch
import torch.nn as nn

from config import DEVICE, EXPERIMENTS, NUM_CLASSES, SEED, IMAGE_SIZE
from dataset import create_dataloaders
from models import create_model


def main():
    print("FRESHSCAN PIPELINE SMOKE TEST")
    print(f"Device: {DEVICE}")

    for experiment_name, experiment_config in EXPERIMENTS.items():
        print(f"\nTesting experiment: {experiment_name}")

        generator = torch.Generator()
        generator.manual_seed(SEED)

        train_loader, val_loader, test_loader, classes = create_dataloaders(
            use_augmentation=experiment_config["augmentation"],
            train_generator=generator
        )

        assert len(classes) == NUM_CLASSES
        assert len(train_loader.dataset) > 0
        assert len(val_loader.dataset) > 0
        assert len(test_loader.dataset) > 0

        print(f"Classes: {len(classes)}")
        print(f"Train images: {len(train_loader.dataset)}")
        print(f"Validation images: {len(val_loader.dataset)}")
        print(f"Test images: {len(test_loader.dataset)}")

        images, labels = next(iter(train_loader))
        print(f"Image batch shape: {images.shape}")
        print(f"Label batch shape: {labels.shape}")

        assert images.shape[1:] == (3, IMAGE_SIZE, IMAGE_SIZE)
        assert labels.min() >= 0
        assert labels.max() < NUM_CLASSES

        model = create_model(experiment_config["model"]).to(DEVICE)
        model.eval()
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.inference_mode():
            outputs = model(images)

        print(f"Output shape: {outputs.shape}")

        criterion = nn.CrossEntropyLoss()
        loss = criterion(outputs, labels)
        print(f"Test loss: {loss.item():.4f}")

        assert outputs.shape == (images.shape[0], NUM_CLASSES)
        assert torch.isfinite(outputs).all().item()
        assert torch.isfinite(loss).item()

        print("PASS")

        del model, images, labels, outputs, loss
        del train_loader, val_loader, test_loader

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    print("ALL PIPELINE TESTS PASSED")

if __name__ == "__main__":
    main()
