from bestHyperparameters import BEST_HYPERPARAMETERS
from TrajectoryDataset import TrajectoryDataset
from trainAndEvaluate import train_and_evaluate
from config import TRAIN_DIR, VAL_DIR, MAX_HISTORY_LENGTH


if __name__ == "__main__":
    # Prepare datasets
    print("Preparing datasets...")
    train_dataset = TrajectoryDataset(TRAIN_DIR, MAX_HISTORY_LENGTH)
    val_dataset = TrajectoryDataset(VAL_DIR, MAX_HISTORY_LENGTH)

    val_loss, model_path, model = train_and_evaluate(
        train_dataset,
        val_dataset,
        rnn_type=BEST_HYPERPARAMETERS["rnn_type"],
        hidden_dim=BEST_HYPERPARAMETERS["hidden_dim"],
        num_layers=BEST_HYPERPARAMETERS["num_layers"],
        dropout_rate=BEST_HYPERPARAMETERS["dropout_rate"],
        learning_rate=BEST_HYPERPARAMETERS["learning_rate"],
        batch_size=BEST_HYPERPARAMETERS["batch_size"],
    )

    print(f"Best validation loss: {val_loss}")
    print(f"Model saved to {model_path}")
