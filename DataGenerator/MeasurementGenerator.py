import numpy as np
from scipy.stats import poisson, multivariate_normal


class MeasurementGenerator:
    def __init__(
        self,
        fov_rectangle: np.ndarray,
        clutter_intensity_per_unit: float,
        R: np.ndarray,
        detection_probability: float = 1,
    ):
        """
        Initialize the measurement generator.

        :param fov_rectangle: The field of view rectangle given by the bottom-left and top-right
            corners.
        :param clutter_intensity_per_unit: The clutter intensity per unit area.
        :param R: The measurement covariance.
        :param detection_probability: The probability of detecting a target.
        """
        self.fov_rectangle = fov_rectangle
        self.clutter_intensity_per_unit = clutter_intensity_per_unit
        self.R = R
        self.detection_probability = detection_probability
        self.clutter = np.array([])
        self.target = None

    def generate_measurements(self, target_position: np.ndarray) -> np.ndarray:
        """
        Generate measurements for a single target position.

        :param target_position: The position of the target.
        :return: The generated measurements.
        """
        measurements = self.generate_clutter()
        self.target = None
        if np.random.rand() < self.detection_probability:
            self.target = self.measure_target(target_position)
            measurements = np.vstack([measurements, self.target])
        return measurements

    def generate_clutter(self) -> np.ndarray:
        """
        Generate clutter measurements.

        :return: The generated clutter measurements.
        """
        bottom_left, top_right = self.fov_rectangle
        fov_area = (top_right[0] - bottom_left[0]) * (top_right[1] - bottom_left[1])
        num_clutter_points = poisson.rvs(self.clutter_intensity_per_unit * fov_area)
        self.clutter = np.random.uniform(
            bottom_left, top_right, (num_clutter_points, 2)
        )
        return self.clutter.copy()

    def measure_target(self, target_position: np.ndarray) -> np.ndarray:
        """
        Add random noise to the target's position based on the covariance R.

        :param target_position: The real position of the target.
        :return: The target's position with added noise.
        """
        noise = multivariate_normal(mean=np.zeros(2), cov=self.R).rvs()
        return target_position + noise
