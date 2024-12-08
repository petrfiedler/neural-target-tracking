import numpy as np
from .CVM import CVM, H
from NeuralNetwork import TrainedRecurrentModel
from config import MAX_HISTORY_LENGTH
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2, multivariate_normal
from numpy.linalg import LinAlgError


class PDANN:
    """
    Probabilistic Data Association (PDA) filter with Neural Network (NN) for tracking
    a target in 2D space using cluttered measurements.
    """

    def __init__(
        self,
        Q: np.ndarray,
        R: np.ndarray,
        x_init: np.ndarray,
        P_init: np.ndarray,
        clutter_intensity: float = 0,
        detection_probability: float = 1,
        gating_probability: float = 0.99,
    ):
        """
        Initialize the PDA filter with the CVM model.

        :param Q: Process noise covariance matrix (4x4).
        :param R: Measurement noise covariance matrix (2x2).
        :param x_init: Initial state vector (4x1).
        :param P_init: Initial covariance matrix (4x4).
        :param clutter_intensity: Clutter intensity per unit square.
        :param detection_probability: Probability of detection.
        :param gating_probability: Probability that a measurement lies within the gate.
        """
        self.cvm = CVM(Q, R)
        self.nn = TrainedRecurrentModel()
        self.x = x_init
        self.x_history = [x_init]
        self.predicted_x = None
        self.P = P_init
        self.P_history = [P_init]
        self.predicted_P = None
        self.clutter_intensity = clutter_intensity
        self.detection_probability = detection_probability
        self.gating_probability = gating_probability

        self.cubature_points = None
        self.transformed_points = None

        # calculate the mahalanobis distance threshold for given gating probability
        self.gamma_sqrt = np.sqrt(chi2.ppf(self.gating_probability, df=2))

    def predict(self):
        """
        Predict the next state of the system.
        """
        # generate cubature points for the unscented transform
        cubature_points = self.generate_cubature_points(self.x, self.P)

        # propagate the cubature points through the neural network
        transformed_points = []
        short_history = np.array(self.x_history[-MAX_HISTORY_LENGTH:])
        for point in cubature_points:
            short_history[-1] = point
            transformed_point = self.nn.predict(short_history)
            transformed_points.append(transformed_point)
        transformed_points = np.array(transformed_points)

        self.transformed_points = transformed_points

        # predict the state
        self.x = np.average(transformed_points, axis=0)
        self.predicted_x = self.x.copy()

        # predict the covariance
        P_predicted = np.zeros((4, 4))
        for point in transformed_points:
            P_predicted += np.outer(point, point)
        P_predicted /= len(transformed_points)
        P_predicted -= np.outer(self.x, self.x)
        P_predicted += self.cvm.Q
        self.P = P_predicted
        self.predicted_P = self.P.copy()

    def generate_cubature_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """
        Generate the cubature points for the unscented transform.

        :param x: State vector (4).
        :param P: Covariance matrix (4x4).
        :return: Cubature points (8x4).
        """
        try:
            root = np.linalg.cholesky(4 * P)
        except LinAlgError:
            P = self.make_positive_definite(P)
            root = np.linalg.cholesky(4 * P)

        cubature_points = np.vstack((root, -root))
        cubature_points += x

        self.cubature_points = cubature_points

        return cubature_points

    def make_positive_definite(self, matrix: np.ndarray, epsilon: float = 1e-8):
        """
        Make the matrix positive definite.

        :param matrix: Matrix to make positive definite.
        :param epsilon: Small positive value to add to the diagonal.
        :return: Positive definite matrix.
        """
        matrix = (matrix + matrix.T) / 2

        min_eigval = np.min(np.real(np.linalg.eigvals(matrix)))
        if min_eigval < 0:
            matrix -= min_eigval * np.eye(matrix.shape[0])

        matrix += epsilon * np.eye(matrix.shape[0])
        return matrix

    def update(self, measurements: np.ndarray):
        """
        Update the state estimate based on the cluttered measurements.

        :param measurements: List of m measurements (mx2).
        """
        # non-data dependent precomputations
        predicted_measurement = self.cvm.predict_measurement(self.x)
        innovation_covariance = self.cvm.innovation_covariance(self.P)
        innovation_covariance_inv = np.linalg.inv(innovation_covariance)
        kalman_gain = self.P @ H.T @ innovation_covariance_inv

        # data validation
        validated_measurements = self.validate_measurements(
            measurements, predicted_measurement, innovation_covariance_inv
        )
        if len(validated_measurements) == 0:
            return

        # data association
        likelihood_mvn = multivariate_normal(
            mean=predicted_measurement, cov=innovation_covariance
        )
        likelihoods = likelihood_mvn.pdf(validated_measurements)
        scaled_likelihoods = (
            likelihoods * self.detection_probability / self.clutter_intensity
        )
        likelihood_sum = np.sum(scaled_likelihoods)
        misdetection_probability = (
            1 - self.detection_probability * self.gating_probability
        )
        detected_probabilities = np.atleast_1d(scaled_likelihoods)
        detected_probabilities /= misdetection_probability + likelihood_sum
        misdetection_probability /= misdetection_probability + likelihood_sum

        # state estimation
        innovations = validated_measurements - predicted_measurement
        combined_innovation = np.average(
            innovations, axis=0, weights=detected_probabilities
        )
        self.x += kalman_gain @ combined_innovation
        self.x_history.append(self.x)

        P_updated = self.P - kalman_gain @ innovation_covariance @ kalman_gain.T
        P_misdetection = misdetection_probability * self.P
        P_detection = (1 - misdetection_probability) * P_updated
        spread_innovation_covariance = np.average(
            np.array([np.outer(innov, innov) for innov in innovations]),
            axis=0,
            weights=detected_probabilities,
        ) + np.outer(combined_innovation, combined_innovation)
        P_spread = kalman_gain @ spread_innovation_covariance @ kalman_gain.T
        self.P = P_detection + P_misdetection + P_spread
        self.P_history.append(self.P)

    def validate_measurements(
        self,
        measurements: np.ndarray,
        predicted_measurement: np.ndarray,
        innovation_covariance_inv: np.ndarray,
    ) -> np.ndarray:
        """
        Validate the measurements using the Mahalanobis distance.

        :param measurements: List of m measurements (mx2).
        :param predicted_measurement: Predicted measurement (2x1).
        :param innovation_covariance_inv: Inverse of the innovation covariance matrix (2x2).
        :return: List of validated measurements.
        """
        validated_measurements = []

        for z in measurements:
            distance = mahalanobis(z, predicted_measurement, innovation_covariance_inv)
            if distance < self.gamma_sqrt:
                validated_measurements.append(z)

        return np.array(validated_measurements)

    def step(self, measurements: np.ndarray):
        """
        Perform a single step of the PDA filter.

        :param measurements: List of m measurements (mx2).
        """
        self.predict()
        self.update(measurements)
