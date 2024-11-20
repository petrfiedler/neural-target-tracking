from .RecurrentModel import RecurrentModel
from .bestHyperparameters import BEST_HYPERPARAMETERS
import torch
import numpy as np
import os


class TrainedRecurrentModel:
    def __init__(self):
        self.rnn = RecurrentModel(
            rnn_type=BEST_HYPERPARAMETERS['rnn_type'],
            hidden_dim=BEST_HYPERPARAMETERS['hidden_dim'],
            dropout_rate=BEST_HYPERPARAMETERS['dropout_rate'],
            num_layers=BEST_HYPERPARAMETERS['num_layers']
        )
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'saved-models', 'best_model.pth')
        self.rnn.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    def predict(self, x: np.array) -> np.array:
        """
        Predict the next state given the sequence of previous states.

        :param x: A numpy array of shape (seq_len, state_dim) representing the sequence of previous
            states.
        :return: A numpy array of shape (state_dim,) representing the predicted next state.
        """
        return self.rnn.predict(x)
