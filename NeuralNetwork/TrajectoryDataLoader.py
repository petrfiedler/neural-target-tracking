import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


class TrajectoryDataLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        """
        Custom DataLoader with a default custom collate function for trajectory data.

        :param args: Positional arguments to pass to the parent DataLoader.
        :param kwargs: Keyword arguments to pass to the parent DataLoader.
                       If `collate_fn` is not provided, a default one will be used.
        """
        collate_fn = kwargs.pop("collate_fn", self.default_collate_fn)
        super().__init__(*args, collate_fn=collate_fn, **kwargs)

    @staticmethod
    def default_collate_fn(batch):
        """
        Default collate function for handling trajectory data with variable-length sequences.
        Pads sequences to the same length and returns inputs, targets, and lengths.
        """
        inputs, targets = zip(*batch)
        padded_inputs = pad_sequence(inputs, batch_first=True, padding_value=0)
        lengths = torch.tensor([len(seq) for seq in inputs])
        targets = torch.stack(targets)
        return padded_inputs, targets, lengths
