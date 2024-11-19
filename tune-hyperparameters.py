import os
import logging
from datetime import datetime
import optuna
from optuna.trial import Trial
from config import (
    N_TRIALS,
    TRAIN_DIR_TUNING,
    VAL_DIR_TUNING,
    MAX_HISTORY_LENGTH,
    RNN_TYPE_OPTIONS,
    HIDDEN_DIM_OPTIONS,
    NUM_LAYERS_MIN,
    NUM_LAYERS_MAX,
    DROPOUT_RATE_MIN,
    DROPOUT_RATE_MAX,
    DROPOUT_RATE_STEP,
    LEARNING_RATE_MIN,
    LEARNING_RATE_MAX,
    BATCH_SIZE_OPTIONS,
)
from TrajectoryDataset import TrajectoryDataset
from trainAndEvaluate import train_and_evaluate


def setup_logging():
    os.makedirs("logs", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join("logs", f"optuna_{timestamp}.log")

    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        filemode="w",
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    console.setFormatter(formatter)
    logging.getLogger().addHandler(console)

    logging.info(f"Logging started. Logs will be saved to {log_filename}")
    return log_filename


if __name__ == "__main__":
    # Setup logging
    log_file = setup_logging()

    # Prepare datasets
    logging.info("Preparing datasets...")
    train_dataset = TrajectoryDataset(TRAIN_DIR_TUNING, MAX_HISTORY_LENGTH)
    val_dataset = TrajectoryDataset(VAL_DIR_TUNING, MAX_HISTORY_LENGTH)

    # Define objective function
    def objective(trial: Trial):
        rnn_type = trial.suggest_categorical("rnn_type", RNN_TYPE_OPTIONS)
        hidden_dim = trial.suggest_categorical("hidden_dim", HIDDEN_DIM_OPTIONS)
        dropout_rate = trial.suggest_float(
            "dropout_rate", DROPOUT_RATE_MIN, DROPOUT_RATE_MAX, step=DROPOUT_RATE_STEP
        )
        learning_rate = trial.suggest_float(
            "learning_rate", LEARNING_RATE_MIN, LEARNING_RATE_MAX, log=True
        )
        batch_size = trial.suggest_categorical("batch_size", BATCH_SIZE_OPTIONS)
        num_layers = trial.suggest_int("num_layers", NUM_LAYERS_MIN, NUM_LAYERS_MAX)

        val_loss, _, _ = train_and_evaluate(
            train_dataset,
            val_dataset,
            rnn_type=rnn_type,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
            batch_size=batch_size,
        )
        logging.info(
            f"Trial {trial.number} completed with validation loss: {val_loss:.4f}, "
            f"parameters: {trial.params}"
        )
        return val_loss

    # Optimize hyperparameters
    logging.info("Starting optimization...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=N_TRIALS)

    # Log and save best results
    logging.info("Optimization completed.")
    logging.info(f"Best hyperparameters: {study.best_params}")
    logging.info(f"Best validation loss: {study.best_value:.4f}")

    with open("best_hyperparameters.txt", "w") as f:
        f.write(f"Best hyperparameters: {study.best_params}\n")
        f.write(f"Best validation loss: {study.best_value:.4f}\n")

    logging.info("Results saved to best_hyperparameters.txt")
