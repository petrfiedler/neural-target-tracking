from torch import nn, tensor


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

    def forward(self, state_history_batch: tensor):
        lstm_output, _ = self.lstm(state_history_batch)
        last_hidden_state = lstm_output[:, -1, :]
        output = self.fc(last_hidden_state)
        return output
