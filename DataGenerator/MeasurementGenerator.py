import numpy as np
from scipy.stats import poisson


class MeasurementGenerator:
    def __init__(
        self,
        fov_rectangle: np.ndarray,
        clutter_intensity_per_unit: float,
        detection_probability: float = 1,
    ):
        """
        Initialize the measurement generator.

        :param fov_rectangle: The field of view rectangle given by the bottom-left and top-right
            corners.
        :param clutter_intensity_per_unit: The clutter intensity per unit area.
        :param detection_probability: The probability of detecting a target.
        """
        self.fov_rectangle = fov_rectangle
        self.clutter_intensity_per_unit = clutter_intensity_per_unit
        self.detection_probability = detection_probability

    def generate_measurements(self, target_position: np.ndarray) -> np.ndarray:
        """
        Generate measurements for a single target position.

        :param target_position: The position of the target.
        :return: The generated measurements.
        """
        measurements = self.generate_clutter()
        if np.random.rand() < self.detection_probability:
            measurements = np.vstack([measurements, target_position])
        return measurements

    def generate_clutter(self) -> np.ndarray:
        """
        Generate clutter measurements.

        :return: The generated clutter measurements.
        """
        bottom_left, top_right = self.fov_rectangle
        fov_area = (top_right[0] - bottom_left[0]) * (top_right[1] - bottom_left[1])
        num_clutter_points = poisson.rvs(self.clutter_intensity_per_unit * fov_area)
        clutter = np.random.uniform(bottom_left, top_right, (num_clutter_points, 2))
        return clutter
