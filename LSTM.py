import torch
from torch import nn, Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LSTM(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, dropout_rate: float = 0):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_dim,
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
