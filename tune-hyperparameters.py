from config import TRAIN_DIR_TUNING, VAL_DIR_TUNING, MAX_HISTORY_LENGTH
from TrajectoryDataset import TrajectoryDataset
from TrajectoryDataLoader import TrajectoryDataLoader

if __name__ == "__main__":
    train_dataset = TrajectoryDataset(TRAIN_DIR_TUNING, MAX_HISTORY_LENGTH)
    val_dataset = TrajectoryDataset(VAL_DIR_TUNING, MAX_HISTORY_LENGTH)

    train_dataloader = TrajectoryDataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = TrajectoryDataLoader(val_dataset, batch_size=32, shuffle=False)
