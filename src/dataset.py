import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (
    DATASET_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED
)

def get_transforms(use_augmentation=False):
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    return train_transform, eval_transform


def create_dataloaders(use_augmentation=False, train_generator=None):
    train_transform, eval_transform = get_transforms(use_augmentation)

    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    test_dir = DATASET_DIR / "test"

    for directory in [train_dir, val_dir, test_dir]:
        if not directory.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {directory}\n"
                "Expected dataset_clean/train, dataset_clean/val, and dataset_clean/test."
            )

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

    expected_classes = train_dataset.class_to_idx
    if val_dataset.class_to_idx != expected_classes:
        raise ValueError("Train and validation class mappings do not match.")
    if test_dataset.class_to_idx != expected_classes:
        raise ValueError("Train and test class mappings do not match.")

    if train_generator is None:
        train_generator = torch.Generator()
        train_generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=train_generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader, train_dataset.classes
