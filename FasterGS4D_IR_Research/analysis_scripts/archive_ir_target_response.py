"""Archive a finished Phase11 state without reading or selecting directions.

Structural checks only; the separately frozen presenter remains responsible
for the complete four-state scientific report. No result or partial is edited.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = ('C15', 'C30', 'W15', 'W30')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', choices=STATES, required=True)
    parser.add_argument('--archive', action='store_true', help='Default is structural inspection without writes')
    args = parser.parse_args()
    name = f'ir_target_response_{args.state}_attempt1'
    out = ROOT / 'reports' / name
    process_path = ROOT / 'reports' / f'{name}_process.json'
    result_path = out / 'result.json'
    result, process = read(result_path), read(process_path)
    require(process['actual_exit_code'] == 0 and process['state'] == args.state and process['source_commit'] == '3ce10ba',
            'Missing successful actual process receipt or source identity')
    require(result['state_id'] == args.state and result['schema'] == 'ir_target_response.response.v1' and result['complete'],
            'State response incomplete')
    require(result['final_checks'] == {'restored_exactly': True, 'inputs_unchanged': True, 'model_saved': False},
            'Final restoration/input checks failed')
    metadata_path = ROOT / 'reports/ir_target_response_inspect_attempt2/metadata.json'
    metadata = read(metadata_path)
    require(sha(metadata_path) == result['metadata_sha256'] and result['snapshot_sha256'] == metadata['states'][args.state]['sha256'],
            'Metadata or state binding differs')
    require(len(result['theta0_calibration']['records']) == 16, 'Incomplete theta0 calibration')
    require(len(result['conditions']) == 8, 'Incomplete batch matrix')
    for batch, condition in enumerate(result['conditions']):
        require(condition['batch'] == batch and len(condition['gradient_generations']) == 2, 'Incomplete generation matrix')
        for generation, row in enumerate(condition['gradient_generations']):
            order = ['R_pre', 'C', 'R_mid', 'W', 'R_post'] if generation == 0 else ['R_pre', 'W', 'R_mid', 'C', 'R_post']
            require(row['generation'] == generation and row['observer_order'] == order and row['restoration_exact'],
                    'Generation order or restoration changed')
            require(set(row['states']) == set(order), 'Missing endpoint block')
            for block in row['states'].values():
                require(len(block['records']) == 4 and all(len(record['frames']) == 8 for record in block['records']),
                        'Incomplete observer repetitions')
    require([p.name for p in sorted(out.glob('partial_*.json'))] == [f'partial_{i:03d}.json' for i in range(17)],
            'Expected 17 preserved partial snapshots')
    log = ROOT / process['log']
    require(log.resolve().is_relative_to(ROOT / 'logs') and log.is_file(), 'Original process log missing')
    receipt = {'state': args.state, 'complete': True, 'actual_exit_code': 0,
               'source_unchanged': result['final_checks']['inputs_unchanged'],
               'result_sha256': sha(result_path), 'process_receipt_sha256': sha(process_path),
               'metadata_sha256': sha(metadata_path), 'original_log_sha256': sha(log),
               'quality_direction_interpreted': False,
               'all_four_result_files_present': all((ROOT / 'reports' / f'ir_target_response_{state}_attempt1/result.json').exists()
                                                   for state in STATES),
               'structural_counts': {'batches': 8, 'gradient_generations_per_batch': 2,
                                     'theta0_repetitions': 16, 'blocks_per_generation': 5,
                                     'repetitions_per_block': 4, 'observers_per_repeat': 8},
               'elapsed_seconds': result['elapsed_seconds']}
    if args.archive:
        archived_log, archived_receipt = out / 'process.log.gz', out / 'archive_receipt.json'
        require(not archived_log.exists() and not archived_receipt.exists(), 'Refusing to overwrite archive')
        with archived_log.open('xb') as stream:
            stream.write(gzip.compress(log.read_bytes(), mtime=0))
        receipt['archived_log_sha256'] = sha(archived_log)
        with archived_receipt.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
