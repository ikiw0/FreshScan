import json
import csv
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from config import DEVICE, EXPERIMENTS, NUM_CLASSES
from dataset import create_dataloaders
from models import create_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
CONFUSION_DIR = PROJECT_ROOT / "results" / "confusion_matrix"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
CONFUSION_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)

    return average_loss, all_labels, all_predictions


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
        "macro_f1": float(f1)
    }


def save_confusion_matrix(labels, predictions, class_names, experiment_name):
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(class_names)))
    )

    matrix_path = CONFUSION_DIR / f"{experiment_name}_confusion_matrix.png"
    csv_path = CONFUSION_DIR / f"{experiment_name}_confusion_matrix.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + class_names)

        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name] + row.tolist())

    figure_size = max(12, len(class_names) * 0.8)

    plt.figure(figsize=(figure_size, figure_size * 0.8))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix - {experiment_name}")
    plt.colorbar()

    positions = np.arange(len(class_names))

    plt.xticks(positions, class_names, rotation=90)
    plt.yticks(positions, class_names)

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] > threshold else "black"
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color=color,
                fontsize=7
            )

    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(matrix_path, dpi=300)
    plt.close()

    print(f"Confusion matrix saved: {matrix_path}")


def save_classification_report(labels, predictions, class_names, experiment_name):
    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_path = METRICS_DIR / f"{experiment_name}_classification_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"Classification report saved: {report_path}")

    return report


def main():
    print("FRESHSCAN MODEL EVALUATION")
    print(f"Device: {DEVICE}")
    print(f"Number of classes: {NUM_CLASSES}")

    _, _, test_loader, class_names = create_dataloaders(
        use_augmentation=False
    )

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(class_names)}."
        )

    criterion = nn.CrossEntropyLoss()
    all_results = []

    print(f"\nTest images: {len(test_loader.dataset)}")
    print(f"Classes: {len(class_names)}")

    for experiment_name, experiment_config in EXPERIMENTS.items():
        print("\n" + "=" * 50)
        print(f"EVALUATING: {experiment_name.upper()}")
        print("=" * 50)

        checkpoint_path = CHECKPOINT_DIR / f"{experiment_name}_best.pth"

        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            raise FileNotFoundError(checkpoint_path)

        model = create_model(experiment_config["model"]).to(DEVICE)

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.to(DEVICE)

        test_loss, labels, predictions = evaluate_model(
            model,
            test_loader,
            criterion
        )

        metrics = calculate_metrics(labels, predictions)

        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {metrics['accuracy']:.4f}")
        print(f"Test Precision: {metrics['precision']:.4f}")
        print(f"Test Recall: {metrics['recall']:.4f}")
        print(f"Test Macro F1: {metrics['macro_f1']:.4f}")

        save_confusion_matrix(
            labels,
            predictions,
            class_names,
            experiment_name
        )

        report = save_classification_report(
            labels,
            predictions,
            class_names,
            experiment_name
        )

        result = {
            "experiment": experiment_name,
            "model": experiment_config["model"],
            "test_loss": float(test_loss),
            **metrics,
            "classification_report": report
        }

        all_results.append(result)

        del model

    summary = [
        {
            "experiment": result["experiment"],
            "model": result["model"],
            "test_loss": result["test_loss"],
            "accuracy": result["accuracy"],
            "precision": result["precision"],
            "recall": result["recall"],
            "macro_f1": result["macro_f1"]
        }
        for result in all_results
    ]

    summary_path = METRICS_DIR / "test_results.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    csv_path = METRICS_DIR / "test_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "experiment",
            "model",
            "test_loss",
            "accuracy",
            "precision",
            "recall",
            "macro_f1"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 50)
    print("FINAL TEST RESULTS")
    print("=" * 50)

    for result in summary:
        print(
            f"{result['experiment']:15} | "
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Macro F1: {result['macro_f1']:.4f}"
        )

    best_result = max(summary, key=lambda result: result["macro_f1"])

    print("\nBest model based on Test Macro F1:")
    print(f"Experiment: {best_result['experiment']}")
    print(f"Model: {best_result['model']}")
    print(f"Macro F1: {best_result['macro_f1']:.4f}")

    print(f"\nResults saved to: {METRICS_DIR}")
    print(f"Confusion matrices saved to: {CONFUSION_DIR}")
    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()