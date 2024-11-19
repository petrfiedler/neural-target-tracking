from config import TRAIN_DIR_TUNING, VAL_DIR_TUNING, MAX_HISTORY_LENGTH
from TrajectoryDataset import TrajectoryDataset
import numpy as np
from trainAndEvaluate import train_and_evaluate

if __name__ == "__main__":
    # prepare datasets
    print("Preparing datasets...")
    train_dataset = TrajectoryDataset(TRAIN_DIR_TUNING, MAX_HISTORY_LENGTH)
    val_dataset = TrajectoryDataset(VAL_DIR_TUNING, MAX_HISTORY_LENGTH)

    # train and evaluate
    print("Training...")
    best_val_loss, _, model = train_and_evaluate(
        train_dataset,
        val_dataset,
        rnn_type="LSTM",
        num_layers=1,
    )

    # try to predict
    print("Predicting:")
    seq = np.array([[0, 0, 1, 1], [1, 1, 1, 1], [2, 2, 1, 1], [3, 3, 1, 1]])
    print(f"Input sequence:\n{seq}")
    pred = model.predict(seq)
    print(f"Predicted next state: {pred}")
