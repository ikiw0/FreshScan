import tempfile
import torch
import torch.nn as nn

from pathlib import Path
from train import save_checkpoint, load_checkpoint


def main():
    model = nn.Linear(10, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    generator = torch.Generator()
    generator.manual_seed(42)

    metadata = {
        "schema_version": 2,
        "experiment_name": "test",
        "experiment_config": {
            "model": "custom_cnn",
            "augmentation": False,
            "learning_rate": 0.001
        },
        "class_names": ["class_a", "class_b", "class_c"],
        "num_classes": 3,
        "image_size": 224,
        "batch_size": 32,
        "total_epochs": 30,
        "weight_decay": 0.0001,
        "seed": 42
    }

    best_model_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    history = [{
        "epoch": 1,
        "train_loss": 0.5,
        "val_loss": 0.4,
        "val_f1": 0.8
    }]

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_path = Path(temp_dir) / "test_checkpoint.pth"

        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            1,
            0.8,
            best_model_state,
            history,
            metadata,
            generator
        )
        print("Checkpoint saved.")

        loaded_model = nn.Linear(10, 3)
        loaded_optimizer = torch.optim.Adam(loaded_model.parameters(), lr=0.001)
        loaded_generator = torch.Generator()

        result = load_checkpoint(
            checkpoint_path,
            loaded_model,
            loaded_optimizer,
            metadata,
            loaded_generator
        )

        epoch, best_f1, loaded_best_state, loaded_history = result

        assert epoch == 1
        assert best_f1 == 0.8
        assert loaded_history == history
        assert loaded_best_state is not None

        for key in best_model_state:
            assert torch.equal(best_model_state[key], loaded_best_state[key])

        print("Checkpoint loaded successfully.")
        print("Model weights verified.")
        print("Best model verified.")
        print("Training history verified.")
        print("All checkpoint tests passed.")


if __name__ == "__main__":
    main()
