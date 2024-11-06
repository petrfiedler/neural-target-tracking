import numpy as np
from scipy.stats import multivariate_normal


class TrackGenerator:
    def __init__(self):
        self.track = []
        self.turn_rate = 0.1

    def reset(self):
        self.__init__()

    def initial_state(self):
        return self.track[0]

    def generate_track(
        self,
        initial_center: np.ndarray = None,
        initial_velocity_radius: int = 1,
        steps: int = 100,
    ) -> np.ndarray:
        self.reset()
        self.initialize_track(initial_center, initial_velocity_radius)

        for _ in range(steps):
            state = self.generate_next_state()
            self.track.append(state)

        return np.array(self.track)

    def generate_next_state(self):
        prev_state = self.track[-1]

        # CVM model
        dt = 1
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])

        q = 0.05
        Q = q * np.array(
            [
                [dt**3 / 3, 0, dt**2 / 2, 0],
                [0, dt**3 / 3, 0, dt**2 / 2],
                [dt**2 / 2, 0, dt, 0],
                [0, dt**2 / 2, 0, dt],
            ]
        )

        new_state = F @ prev_state + multivariate_normal.rvs(cov=Q)

        return new_state

    def initialize_track(
        self,
        initial_center: np.ndarray = None,
        initial_velocity_radius: int = 1,
    ):
        """
        Initialize the track at a given center with added random velocity sampled from
        a circle.

        :param initial_center: The center of the track.
        :param initial_velocity_radius: The radius of the circle.
        """
        if initial_center is None:
            initial_center = np.array([0, 0, 0, 0])
        assert initial_center.shape == (4,), "Initial center must be a 4D vector"

        initial_velocity = self.sample_within_circle(initial_velocity_radius)
        velocity_addition = np.array([0, 0, initial_velocity[0], initial_velocity[1]])
        initial_state = initial_center + velocity_addition

        self.track = [initial_state]

    def sample_within_circle(self, radius: int = 1):
        """
        Sample a point within a circle of a given radius.

        :param radius: The radius of the circle.
        """
        angle = np.random.rand() * 2 * np.pi
        radius = np.sqrt(np.random.rand()) * radius
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        return np.array([x, y])


from matplotlib import pyplot as plt

track = TrackGenerator().generate_track(steps=100)

x_abs_max = np.max(np.abs(track[:, 0]))
y_abs_max = np.max(np.abs(track[:, 1]))
abs_max = max(x_abs_max, y_abs_max)
padding = 0.1 * abs_max
limit = abs_max + padding

plt.scatter(track[:, 0], track[:, 1], s=1)

plt.xlim(-limit, limit)
plt.ylim(-limit, limit)

plt.gca().set_aspect("equal", adjustable="box")
plt.show()
