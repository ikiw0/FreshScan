import os
import random
import json
import csv
import numpy as np
import torch
import torch.nn as nn

from torch.optim import Adam
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from config import (
    DEVICE,
    EXPERIMENTS,
    EPOCHS,
    WEIGHT_DECAY,
    CHECKPOINT_DIR,
    METRICS_DIR,
    SEED,
    NUM_CLASSES,
    IMAGE_SIZE,
    BATCH_SIZE
)

from dataset import create_dataloaders
from models import create_model


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def calculate_metrics(labels, predictions):
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }


def atomic_save(data, path):
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(data, temporary_path)
    os.replace(temporary_path, path)


def atomic_save_json(data, path):
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    os.replace(temporary_path, path)


def save_history(history, output_path):
    if not history:
        return

    temporary_path = output_path.with_name(output_path.name + ".tmp")
    with open(temporary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary_path, output_path)


def get_cpu_state_dict(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_predictions = []

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    metrics = calculate_metrics(all_labels, all_predictions)
    return epoch_loss, metrics


def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    metrics = calculate_metrics(all_labels, all_predictions)
    return epoch_loss, metrics


def get_experiment_metadata(experiment_name, experiment_config, class_names):
    return {
        "schema_version": 2,
        "experiment_name": experiment_name,
        "experiment_config": experiment_config,
        "class_names": class_names,
        "num_classes": NUM_CLASSES,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "total_epochs": EPOCHS,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED
    }


def validate_checkpoint_metadata(checkpoint, expected_metadata):
    if checkpoint.get("schema_version") != 2:
        raise ValueError(
            "Checkpoint schema mismatch. Use a compatible checkpoint or start a new experiment."
        )

    for key, expected_value in expected_metadata.items():
        if checkpoint.get(key) != expected_value:
            raise ValueError(
                f"Checkpoint mismatch for '{key}'. Expected: {expected_value}, "
                f"Found: {checkpoint.get(key)}"
            )


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_f1,
    best_model_state,
    history,
    metadata,
    train_generator
):
    checkpoint = {
        **metadata,
        "epoch": epoch,
        "model_state_dict": get_cpu_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_f1": best_f1,
        "best_model_state_dict": best_model_state,
        "history": history,
        "train_generator_state": train_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate()
    }

    if torch.backends.mps.is_available():
        checkpoint["mps_rng_state"] = torch.mps.get_rng_state()

    atomic_save(checkpoint, path)


def load_checkpoint(path, model, optimizer, metadata, train_generator):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    validate_checkpoint_metadata(checkpoint, metadata)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if checkpoint["epoch"] < 0 or checkpoint["epoch"] > EPOCHS:
        raise ValueError("Invalid checkpoint epoch.")

    best_model_state = checkpoint.get("best_model_state_dict")
    if best_model_state is None:
        raise ValueError("Best model state missing from checkpoint.")

    torch.set_rng_state(checkpoint["torch_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    train_generator.set_state(checkpoint["train_generator_state"])

    if "mps_rng_state" in checkpoint and torch.backends.mps.is_available():
        torch.mps.set_rng_state(checkpoint["mps_rng_state"])

    return (
        checkpoint["epoch"],
        checkpoint["best_f1"],
        best_model_state,
        checkpoint["history"]
    )


def run_experiment(experiment_name, experiment_config):
    print(f"EXPERIMENT: {experiment_name.upper()}")

    set_seed()

    checkpoint_path = CHECKPOINT_DIR / f"{experiment_name}_latest.pth"
    best_model_path = CHECKPOINT_DIR / f"{experiment_name}_best.pth"
    history_path = METRICS_DIR / f"{experiment_name}_history.csv"
    completion_path = CHECKPOINT_DIR / f"{experiment_name}_completed.json"

    if completion_path.exists():
        print("Experiment already completed. Training skipped.")
        return

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    train_loader, val_loader, _, class_names = create_dataloaders(
        use_augmentation=experiment_config["augmentation"],
        train_generator=train_generator
    )

    metadata = get_experiment_metadata(
        experiment_name,
        experiment_config,
        class_names
    )

    model = create_model(experiment_config["model"]).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=experiment_config["learning_rate"],
        weight_decay=WEIGHT_DECAY
    )

    start_epoch = 0
    best_f1 = -1.0
    best_model_state = None
    history = []

    if checkpoint_path.exists():
        print("Checkpoint detected. Validating checkpoint...")
        start_epoch, best_f1, best_model_state, history = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            metadata,
            train_generator
        )
        print(f"Checkpoint validated. Resuming from epoch {start_epoch + 1}.")

        if not best_model_path.exists():
            atomic_save(best_model_state, best_model_path)
            print("Best model recovered from checkpoint.")

    elif best_model_path.exists():
        raise FileNotFoundError(
            "Best model exists but latest checkpoint is missing. Refusing to start from scratch."
        )

    for epoch in range(start_epoch, EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_metrics = validate(
            model,
            val_loader,
            criterion
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"]
        }

        history.append(row)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_metrics['accuracy']:.4f}"
        )
        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_model_state = get_cpu_state_dict(model)
            print("Best model updated!")

        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch + 1,
            best_f1,
            best_model_state,
            history,
            metadata,
            train_generator
        )

        atomic_save(best_model_state, best_model_path)
        save_history(history, history_path)
        print("Checkpoint and history saved.")

    completion_data = {
        **metadata,
        "completed_epochs": EPOCHS,
        "best_validation_macro_f1": best_f1
    }

    atomic_save_json(completion_data, completion_path)
    print(f"{experiment_name.upper()} COMPLETED")
    print(f"Best Validation Macro F1: {best_f1:.4f}")


def main():
    print("FRESHSCAN TRAINING PIPELINE")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Classes: {NUM_CLASSES}")

    for experiment_name, experiment_config in EXPERIMENTS.items():
        run_experiment(experiment_name, experiment_config)

    print("\nAll experiments finished!")

if __name__ == "__main__":
    main()