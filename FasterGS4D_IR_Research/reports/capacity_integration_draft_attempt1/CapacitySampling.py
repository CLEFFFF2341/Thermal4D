"""Independent, precomputed view order for the unactivated capacity comparison.

The shuffle distribution is random without replacement per epoch, like the
native sampler. The Python Random generator and resulting order are explicitly
different from the historical global-CUDA stream. All new arms share this order.
"""
from __future__ import annotations

import hashlib
import json
import random


def view_sequence(seed, num_elements=644, total=120000):
    if type(seed) is not int or type(num_elements) is not int or type(total) is not int:
        raise ValueError('Sampler settings must be integers')
    if num_elements < 1 or total < 0:
        raise ValueError('Invalid sampler dimensions')
    generator = random.Random(seed)
    indices = list(range(num_elements))
    result = []
    while len(result) < total:
        generator.shuffle(indices)
        result.extend(indices[:min(num_elements, total - len(result))])
    return result


def sequence_digest(sequence):
    return hashlib.sha256(json.dumps(sequence, separators=(',', ':')).encode('ascii')).hexdigest()


class FixedSequenceSampler:
    """Pickle-safe DatasetSampler.id_sampler replacement, currently not wired in.

    Construction receives already generated, validated integer rows. Only get()
    imports Torch, to satisfy the existing DatasetSampler.get(...).item() API.
    The cursor fails closed at exhaustion; it never silently starts a new epoch.
    """
    def __init__(self, sequence, num_elements):
        if type(num_elements) is not int or num_elements <= 0:
            raise ValueError('Invalid number of views')
        if not sequence or any(type(i) is not int or not 0 <= i < num_elements for i in sequence):
            raise ValueError('Invalid frozen sequence')
        self.indices = tuple(sequence)
        self.num_elements = num_elements
        self.current_id = 0
        self.sequence_sha256 = sequence_digest(sequence)

    def next_ids(self, num_samples):
        if type(num_samples) is not int or num_samples <= 0:
            raise ValueError('Sample count must be a positive integer')
        if self.current_id + num_samples > len(self.indices):
            raise ValueError('Frozen view sequence exhausted')
        result = self.indices[self.current_id:self.current_id + num_samples]
        self.current_id += num_samples
        return result

    def get(self, num_samples):
        import torch
        return torch.tensor(self.next_ids(num_samples), dtype=torch.int64, device='cpu')
