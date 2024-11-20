from RecurrentModel import RecurrentModel
from bestHyperparameters import BEST_HYPERPARAMETERS
import torch
import numpy as np


class TrainedRecurrentModel:
    def __init__(self):
        self.rnn = RecurrentModel(
            rnn_type=BEST_HYPERPARAMETERS['rnn_type'],
            hidden_dim=BEST_HYPERPARAMETERS['hidden_dim'],
            dropout_rate=BEST_HYPERPARAMETERS['dropout_rate'],
            num_layers=BEST_HYPERPARAMETERS['num_layers']
        )
        self.rnn.load_state_dict(torch.load('best_model.pth', map_location=torch.device('cpu')))

    def predict(self, x: np.array) -> np.array:
        """
        Predict the next state given the sequence of previous states.

        :param x: A numpy array of shape (seq_len, state_dim) representing the sequence of previous
            states.
        :return: A numpy array of shape (state_dim,) representing the predicted next state.
        """
        return self.rnn.predict(x)
