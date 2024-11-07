import numpy as np
from scipy.stats import multivariate_normal
from matplotlib import pyplot as plt
import os


class TrackGenerator:
    def __init__(self):
        """
        Initialize the track generator.
        """
        self.track: list[np.ndarray] = []
        self.turn_rate: float = np.random.rand()
        self.dt: float = 1
        self.sine_t: float = 0
        self.sine_amplitude: float = 1

        # markov chain state changes with a given probability uniformly to any state
        self.markov_states: list[str] = ["CVM", "CT", "sine"]
        self.markov_state: str = np.random.choice(self.markov_states)
        self.markov_change_prob: float = 0.1
        self.markov_history: list[str] = [self.markov_state]

    def reset(self):
        """
        Reset the track generator.
        """
        self.__init__()

    def initial_state(self) -> np.ndarray:
        """
        Return the initial state of the track.
        """
        return self.track[0]

    def generate_track(
        self,
        initial_center: np.ndarray = None,
        initial_velocity_radius: int = 1,
        steps: int = 100,
    ) -> np.ndarray:
        """
        Generate a track with a given number of steps.

        :param initial_center: The center of the initialization point.
        :param initial_velocity_radius: The radius of the initial velocity sampling
            circle.
        :param steps: The number of steps to generate.

        :return: The generated track as an array of states.
        """
        self.reset()
        self.initialize_track(initial_center, initial_velocity_radius)

        for _ in range(steps):
            state = self.generate_next_state()
            self.track.append(state)

        return np.array(self.track)

    def generate_next_state(self):
        """
        Generate the next state of the track.
        """
        prev_state = self.track[-1]

        new_state = self.markov_transition(prev_state)

        new_state = self.add_noise(new_state)

        return new_state

    def markov_transition(self, prev_state: np.ndarray) -> np.ndarray:
        """
        Transition the markov state based on the current markov state.

        :param prev_state: The previous state.

        :return: The new state.
        """
        if np.random.rand() < self.markov_change_prob:
            prev_markov_state = self.markov_state
            self.markov_state = np.random.choice(self.markov_states)
            if prev_markov_state != self.markov_state:
                self.initialize_new_markov_state()
        self.markov_history.append(self.markov_state)

        if self.markov_state == "CVM":
            return self.cvm_state_transition(prev_state)
        elif self.markov_state == "CT":
            return self.ct_state_transition(prev_state)
        elif self.markov_state == "sine":
            return self.sine_state_transition(prev_state)
        else:
            raise ValueError(f"Invalid markov state: {self.markov_state}")

    def initialize_new_markov_state(self):
        """
        Initialize the newly transitioned markov state.
        """
        if self.markov_state == "sine":
            self.sine_t = 1

        if self.markov_state == "CT":
            self.turn_rate = np.random.rand()

    def cvm_state_transition(self, prev_state: np.ndarray) -> np.ndarray:
        """
        Perform a constant velocity model state transition.

        :param prev_state: The previous state.

        :return: The new state.
        """
        F = np.array(
            [[1, 0, self.dt, 0], [0, 1, 0, self.dt], [0, 0, 1, 0], [0, 0, 0, 1]]
        )

        new_state = F @ prev_state

        return new_state

    def ct_state_transition(
        self, prev_state: np.ndarray, turn_rate_var: float = 0.0025
    ) -> np.ndarray:
        """
        Perform a constant turn rate model state transition.

        :param prev_state: The previous state.
        :param turn_rate_var: The variance of the turn rate.

        :return: The new state.
        """
        omega = self.turn_rate
        omega = 0.3
        T = self.dt
        F = np.array(
            [
                [1, 0, np.sin(T * omega) / omega, (-1 + np.cos(T * omega)) / omega],
                [0, 1, (1 - np.cos(T * omega)) / omega, np.sin(T * omega) / omega],
                [0, 0, np.cos(T * omega), -np.sin(T * omega)],
                [0, 0, np.sin(T * omega), np.cos(T * omega)],
            ]
        )
        new_state = F @ prev_state

        self.turn_rate += np.random.normal(0, turn_rate_var)

        return new_state

    def sine_state_transition(
        self, prev_state: np.ndarray, amplitude_noise_var: float = 0.0025
    ) -> np.ndarray:
        """
        Perform a sine state transition.

        :param prev_state: The previous state.
        :param amplitude_noise_var: The variance of the amplitude noise.

        :return: The new state.
        """
        # do a normal CVM transition and add sine value to its orthogonal direction
        new_state = self.cvm_state_transition(prev_state)

        velocity_vector = new_state[2:]
        orthogonal_vector = np.array([velocity_vector[1], -velocity_vector[0]])
        orthogonal_vector = orthogonal_vector / np.linalg.norm(orthogonal_vector)

        self.sine_amplitude = self.sine_amplitude + np.random.normal(
            0, amplitude_noise_var
        )

        sine_value = np.sin(self.sine_t) * self.sine_amplitude
        new_state[:2] += sine_value * orthogonal_vector

        self.sine_t += self.dt

        return new_state

    def add_noise(
        self, state: np.ndarray, noise_intensity: float = 0.005
    ) -> np.ndarray:
        """
        Add noise to the state.

        :param state: The state to add noise to.
        :param noise_intensity: The intensity of the noise.

        :return: The state with added noise.
        """
        Q = noise_intensity * np.array(
            [
                [self.dt**3 / 3, 0, self.dt**2 / 2, 0],
                [0, self.dt**3 / 3, 0, self.dt**2 / 2],
                [self.dt**2 / 2, 0, self.dt, 0],
                [0, self.dt**2 / 2, 0, self.dt],
            ]
        )
        return state + multivariate_normal.rvs(cov=Q)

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


if __name__ == "__main__":
    """
    Example
    """
    np.random.seed(16)

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "font.size": 14,
        }
    )

    generator = TrackGenerator()
    track = generator.generate_track(steps=100)
    markov_history = generator.markov_history

    x_abs_max = np.max(np.abs(track[:, 0]))
    y_abs_max = np.max(np.abs(track[:, 1]))
    abs_max = max(x_abs_max, y_abs_max)
    padding = 0.1 * abs_max
    limit = abs_max + padding

    markov_colors = {
        "CVM": "blue",
        "CT": "red",
        "sine": "green",
    }

    colors = [markov_colors[state] for state in markov_history]

    plt.figure(figsize=(5, 4))

    plt.plot(track[:, 0], track[:, 1], c="black")
    plt.scatter(track[:, 0], track[:, 1], s=5, c="black")

    plt.xlabel("$x$-coordinate")
    plt.ylabel("$y$-coordinate")

    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()

    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/track.pdf")

    plt.show()
