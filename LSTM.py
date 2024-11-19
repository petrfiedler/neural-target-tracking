import torch
from torch import nn, Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import numpy as np


class LSTM(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout_rate: float = 0,
    ):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate,
        )
        self.fc = nn.Linear(hidden_dim, state_dim)

    def forward(self, state_history_batch: Tensor, lengths: Tensor) -> Tensor:
        packed_input = pack_padded_sequence(
            state_history_batch, lengths, batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.lstm(packed_input)
        lstm_output, _ = pad_packed_sequence(packed_output, batch_first=True)
        last_hidden_state = lstm_output[torch.arange(lstm_output.size(0)), lengths - 1]
        output = self.fc(last_hidden_state)
        return output

    def predict(self, state_history: np.array) -> np.array:
        """
        Predict the next state in a trajectory given a history of states.

        :param state_history: History of states to use as input to the model.

        :return: Predicted next state in the trajectory.
        """
        self.eval()

        first_position = state_history[0][:2]
        relative_point = np.concatenate([first_position, [0, 0]])
        state_history = state_history - relative_point

        input_tensor = torch.tensor(state_history, dtype=torch.float32).unsqueeze(0)
        sequence_length = torch.tensor([len(state_history)], dtype=torch.int64)

        with torch.no_grad():
            relative_output = self.forward(input_tensor, sequence_length)

        relative_output = relative_output.squeeze().numpy()
        output = relative_output + relative_point
        return output
