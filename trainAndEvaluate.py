from TrajectoryDataLoader import TrajectoryDataLoader
from TrajectoryDataset import TrajectoryDataset
from RecurrentModel import RecurrentModel
from constants import STATE_DIMENSION
from config import MAX_EPOCHS, PATIENCE
import torch
import torch.nn as nn
import numpy as np
import datetime
from typing import Literal


def train_and_evaluate(
    train_dataset: TrajectoryDataset,
    val_dataset: TrajectoryDataset,
    rnn_type: Literal["LSTM", "GRU"] = "LSTM",
    batch_size: int = 32,
    hidden_dim: int = 16,
    num_layers: int = 2,
    dropout_rate: float = 0,
    learning_rate: float = 1e-3,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
):
    """
    Train and evaluate a recurrent model.

    :param train_dataset: training dataset
    :param val_dataset: validation dataset
    :param rnn_type: type of RNN (LSTM or GRU)
    :param batch_size: batch size
    :param hidden_dim: hidden dimension
    :param num_layers: number of layers
    :param dropout_rate: dropout rate
    :param learning_rate: learning rate
    :param max_epochs: maximum number of epochs
    :param patience: patience for early stopping
    :return best_val_loss: best validation loss
    :return best_model_path: path to the best model
    :return model: trained model
    """
    print("Training model:")
    print(" RNN type:", rnn_type)
    print(" hidden_dim:", hidden_dim)
    print(" num_layers:", num_layers)
    print(f" dropout_rate: {dropout_rate:.1f}")
    print(f" learning_rate: {learning_rate:.6f}")
    print(" batch_size:", batch_size)

    if num_layers < 2:
        dropout_rate = 0

    # set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # prepare dataloaders
    train_dataloader = TrajectoryDataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_dataloader = TrajectoryDataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    # define model
    model = RecurrentModel(
        rnn_type=rnn_type,
        state_dim=STATE_DIMENSION,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
    ).to(device)

    # define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # train model
    best_val_loss = np.inf
    best_model_path = None
    early_stopping_counter = 0

    for epoch in range(max_epochs):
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

        # early stopping
        got_worse = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
            best_model_path = f"saved/{timestamp}.pth"
            torch.save(model.state_dict(), best_model_path)
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            got_worse = True

        print(
            f"Epoch {epoch + 1}/{max_epochs}, Train Loss: {train_loss:.4f}, "
            + f"Val Loss: {val_loss:.4f} {'(-)' if got_worse else ''}"
        )

        if early_stopping_counter >= patience:
            print("Early stopping.")
            model.load_state_dict(torch.load(best_model_path))
            print(f"Best model is at {best_model_path}")
            break

    return best_val_loss, best_model_path, model
