"""Replayable view sampling independent of Gaussian growth's random draws."""
import numpy as np


class ReplayViewSampler:
    def __init__(self,seed,position,num_elements):
        self.seed = int(seed)
        self.position = int(position)
        self.start_position = self.position
        self.num_elements = int(num_elements)
        self.epoch = None
        self.indices = None
        self.trace = []

    def get(self,dataset,ray_batch_size=None):
        assert dataset.mode=='train' and len(dataset)==self.num_elements
        assert ray_batch_size is None
        epoch,offset = divmod(self.position,self.num_elements)
        if self.epoch != epoch:
            self.indices = np.random.default_rng(np.random.SeedSequence([self.seed,epoch])).permutation(self.num_elements)
            self.epoch = epoch
        sample_id = int(self.indices[offset])
        view = dataset[sample_id]
        self.position += 1
        self.trace.append(int(view.frame_idx))
        return dict(sample_id=sample_id,view=view,image_sampler=None,ray_ids=None,ray_batch=None)
