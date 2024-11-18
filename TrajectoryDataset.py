import torch
import numpy as np
import os
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    def __init__(self, directory: str, max_history_length: int):
        """
        Initialize the dataset by loading trajectory data from a directory.

        :param directory: Path to the directory containing trajectory files.
        :param max_history_length: The maximum number of states to use as input history.
        """
        self.inputs, self.targets = self.load_trajectory_data(
            directory, max_history_length
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

    def load_trajectory_data(
        self, directory: str, max_history_length: int
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        Load trajectory data from a directory and prepare input-output sequences for LSTM training.

        :param directory: Path to the directory containing trajectory files.
        :param max_history_length: The number of states to use as input history.

        :return inputs: List of input sequences.
        :return targets: List of target states.
        """
        inputs = []
        targets = []

        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if not os.path.isfile(file_path):
                continue

            trajectory = np.loadtxt(file_path)

            # get up to max_history_length previous states as an imput for the target state
            for target_idx in range(1, len(trajectory)):
                input_start_idx = max(0, target_idx - max_history_length)
                input_sequence = trajectory[input_start_idx:target_idx]
                first_position = input_sequence[0][:2]
                relative_point = np.concatenate([first_position, [0, 0]])
                input_sequence = input_sequence - relative_point
                target = trajectory[target_idx] - relative_point
                input_sequence = torch.tensor(input_sequence, dtype=torch.float32)
                inputs.append(input_sequence)
                targets.append(target)

        targets = torch.tensor(np.array(targets), dtype=torch.float32)

        return inputs, targets
