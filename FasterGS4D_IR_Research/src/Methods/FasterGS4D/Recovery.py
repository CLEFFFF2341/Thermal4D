"""Atomic complete-state snapshots after a completed optimizer iteration."""
import os
import hashlib
from pathlib import Path
import random

import numpy as np
import torch


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def snapshot(trainer):
    import Framework
    return {'version': 1, 'trainer': trainer, 'next_iteration': trainer.model.num_iterations_trained,
            'config_sha256': hashlib.sha256(Framework.config.path.read_bytes()).hexdigest(),
            'manifest_sha256': hashlib.sha256((Path(Framework.config.DATASET.PATH) / 'alignment.json').read_bytes()).hexdigest(),
            'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
            'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all()}


def restore_rng(bundle):
    random.setstate(bundle['rng_python'])
    np.random.set_state(bundle['rng_numpy'])
    torch.set_rng_state(bundle['rng_torch'].cpu())
    torch.cuda.set_rng_state_all([state.cpu() for state in bundle['rng_cuda']])


def prepare_restored_trainer(bundle):
    """Undo Adam.__setstate__'s step-tensor conversion for the native backend."""
    trainer = bundle['trainer']
    assert trainer.model.num_iterations_trained == bundle['next_iteration']
    optimizer = trainer.model.gaussians.optimizer
    if optimizer is None:
        raise ValueError('Recovery requires optimizer state before final cleanup')
    for group in optimizer.param_groups:
        parameter = group['params'][0]
        attr = group['name'] if group['name'] == 'thermal_dc' else '_' + group['name']
        assert parameter is getattr(trainer.model.gaussians, attr), group['name']
        state = optimizer.state.get(parameter, {})
        if isinstance(state.get('step'), torch.Tensor):
            state['step'] = int(state['step'].item())
    return trainer


def save_recovery(trainer):
    completed = trainer.model.num_iterations_trained
    interval = getattr(trainer, 'RECOVERY_INTERVAL', 5000)
    if interval > 0 and (completed % interval == 0 or completed == trainer.NUM_ITERATIONS):
        destination = trainer.checkpoint_directory / f'recovery_{completed:08d}.resume'
        atomic_torch_save(snapshot(trainer), destination)
        print(f'RECOVERY_SAVED {completed} {destination}', flush=True)
