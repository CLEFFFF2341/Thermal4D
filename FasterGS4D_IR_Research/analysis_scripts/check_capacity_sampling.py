"""Freeze two independent training-only index streams; no images, Torch or GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prototypes'))
from capacity_sampling import FixedSequenceSampler, sequence_digest, view_sequence


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output or overwrite')
    before = random.getstate()
    sequences = {str(seed): view_sequence(seed) for seed in (0, 1)}
    require(random.getstate() == before, 'Precomputation consumed global RNG')
    checks = []
    for seed, sequence in sequences.items():
        require(len(sequence) == 120000, 'Wrong observation count')
        for start in range(0, 120000, 644):
            epoch = sequence[start:start + 644]
            require(len(set(epoch)) == len(epoch) and all(0 <= i < 644 for i in epoch), 'Invalid epoch')
            if len(epoch) == 644:
                require(sorted(epoch) == list(range(644)), 'Incomplete permutation')
        require(sequence == view_sequence(int(seed)), 'Private-generator sequence is not reproducible')
        sampler = FixedSequenceSampler(sequence, 644)
        require(sampler.next_ids(643) == tuple(sequence[:643]), 'Cursor prefix differs')
        restored = pickle.loads(pickle.dumps(sampler))
        require(sampler.next_ids(9) == restored.next_ids(9) == tuple(sequence[643:652]), 'Recovery crosses epoch incorrectly')
        require(sampler.current_id == restored.current_id == 652, 'Recovery cursor differs')
        restored.next_ids(120000 - 652)
        rejected = False
        try:
            restored.next_ids(1)
        except ValueError:
            rejected = True
        require(rejected and restored.current_id == 120000, 'Exhaustion changed cursor or silently resumed')
        checks.append({'seed': int(seed), 'count': len(sequence), 'sha256': sequence_digest(sequence),
                       'full_epochs': 120000 // 644, 'partial_epoch_length': 120000 % 644,
                       'first_batch': sequence[:4], 'last_batch': sequence[-4:]})
    require(sequences['0'] != sequences['1'], 'Seed streams are identical')
    require(random.getstate() == before and 'torch' not in sys.modules, 'CPU checks used global RNG or Torch')
    # Verify six arm cursors stay aligned while unrelated work consumes a
    # separate random stream. The full global-state check remains below.
    local = random.Random(914)
    cursors = [FixedSequenceSampler(sequences['0'], 644) for _ in range(6)]
    for _ in range(12):
        batches = []
        for cursor in cursors:
            for __ in range(local.randrange(1, 200)):
                local.random()
            batches.append(cursor.next_ids(4))
        require(all(batch == batches[0] for batch in batches), 'Unrelated draws changed shared views')
    paths = [Path(__file__), ROOT / 'prototypes/capacity_sampling.py',
             ROOT / 'reports/IR_CAPACITY_POPULATION_CONTROL_DRAFT.md']
    result = {'all_passed': True, 'scope': 'pure CPU sampler state/indices, not Trainer or native recovery',
              'sequences': checks, 'common_arm_count': 6, 'global_python_rng_unchanged': random.getstate() == before,
              'torch_imported': False, 'training_activated': False,
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    out.mkdir(parents=True)
    for seed, sequence in sequences.items():
        with (out / f'seed{seed}.json').open('x', encoding='utf-8') as stream:
            json.dump(sequence, stream, separators=(',', ':'))
    with (out / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'all_passed': True, 'sequences': checks, 'training_activated': False}))


if __name__ == '__main__':
    main()
