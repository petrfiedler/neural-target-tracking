from config import TRAIN_DIR_TUNING, VAL_DIR_TUNING, MAX_HISTORY_LENGTH
from constants import STATE_DIMENSION
from TrajectoryDataset import TrajectoryDataset
from TrajectoryDataLoader import TrajectoryDataLoader
from LSTM import LSTM
import torch
import torch.nn as nn
import numpy as np

if __name__ == "__main__":
    # set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # prepare datasets
    print("Preparing datasets...")
    train_dataset = TrajectoryDataset(TRAIN_DIR_TUNING, MAX_HISTORY_LENGTH)
    val_dataset = TrajectoryDataset(VAL_DIR_TUNING, MAX_HISTORY_LENGTH)

    # prepare dataloaders
    print("Preparing dataloaders...")
    train_dataloader = TrajectoryDataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = TrajectoryDataLoader(val_dataset, batch_size=32, shuffle=False)

    # define model
    model = LSTM(state_dim=STATE_DIMENSION, hidden_dim=16).to(device)

    # define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # train model
    print("Training model...")
    best_val_loss = np.inf
    early_stopping_counter = 0
    patience = 3

    epochs = 50
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for i, (inputs, targets, lengths) in enumerate(train_dataloader):
            inputs, targets, lengths = (
                inputs.to(device),
                targets.to(device),
                lengths.to(device),
            )

            optimizer.zero_grad()
            outputs = model(inputs, lengths)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dataloader)

        # validate model
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for inputs, targets, lengths in val_dataloader:
                inputs, targets, lengths = (
                    inputs.to(device),
                    targets.to(device),
                    lengths.to(device),
                )

                outputs = model(inputs, lengths)
                val_loss += criterion(outputs, targets).item()
            val_loss /= len(val_dataloader)

        print(
            f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
        )

        # early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "saved/best_model.pth")
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
        if early_stopping_counter >= patience:
            print("Early stopping.")
            model.load_state_dict(torch.load("saved/best_model.pth"))
            break

    # try to predict
    print("Predicting:")
    seq = np.array([[0, 0, 1, 1], [1, 1, 1, 1], [2, 2, 1, 1], [3, 3, 1, 1]])
    print(f"Input sequence:\n{seq}")
    pred = model.predict(seq)
    print(f"Predicted next state: {pred}")
