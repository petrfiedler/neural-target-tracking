import numpy as np


class CVM:
    """
    Constant Velocity Model (CVM) for tracking a target in 2D space.
    """

    def __init__(self, Q: np.ndarray, R: np.ndarray):
        """
        Initialize the CVM model.

        :param Q: Process noise covariance matrix (4x4).
        :param R: Measurement noise covariance matrix (2x2).
        """
        self.Q = Q
        self.R = R
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])

    def predict(self, x: np.ndarray, P: np.ndarray):
        """
        Predict the next state of the system.

        :param x: State vector (4x1).
        :param P: Covariance matrix (4x4).
        :return: Predicted state vector (4x1) and covariance matrix (4x4).
        """
        x = self.F @ x
        P = self.F @ P @ self.F.T + self.Q
        return x, P

    def predict_measurement(self, x: np.ndarray):
        """
        Predict the next measurement.

        :param x: State vector (4x1).
        :return: Predicted measurement (2x1).
        """
        return self.H @ x

    def innovation_covariance(self, P: np.ndarray):
        """
        Compute the innovation covariance matrix.

        :param P: Covariance matrix (4x4).
        :return: Innovation covariance matrix (2x2).
        """
        return self.H @ P @ self.H.T + self.R
