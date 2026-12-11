"""Prepare the frozen, conditional phase-05 wrong-time IR control (CPU only).

No training imports or image decoding. --prepare hashes only optimization-side
IR files; validation/test image paths are inspected as metadata, never opened.
Every output must be absent. Preparation does not activate an experiment.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
import shutil
import struct


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/validation'
DESTINATION = ROOT / 'data/validation_wrongtime'
AUDIT = ROOT / 'reports/phase05_wrongtime_mapping.json'
PROTOCOL = ROOT / 'reports/PROTOCOL_05B_WRONG_TIME.md'
CONFIG_PAIRS = (
    ('val_irbatch_s0', 'val_irwrongtime_s0'),
    ('val_irbatch_s1', 'val_irwrongtime_s1'),
    ('smoke_irbatch_s0', 'smoke_irwrongtime_s0'),
)
FRAME_NAME = re.compile(r'Hair_dryer_dark_(left|right)_(rgb|thermal)_(\d{4})\.png')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_digest(value):
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False).encode('utf-8'))


def hash_file(path, *, png_shape=None):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        first = stream.read(1024 * 1024)
        if png_shape is not None:
            require(first[:8] == b'\x89PNG\r\n\x1a\n' and first[12:16] == b'IHDR',
                    f'Not a PNG: {path}')
            require(struct.unpack('>II', first[16:24]) == png_shape,
                    f'Unexpected training IR dimensions: {path}')
        digest.update(first)
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_identity(frame):
    rgb = FRAME_NAME.fullmatch(PureWindowsPath(frame['rgb']).name)
    ir = FRAME_NAME.fullmatch(PureWindowsPath(frame['thermal']).name)
    require(rgb is not None and ir is not None, 'Unexpected source frame filename')
    require(rgb[2] == 'rgb' and ir[2] == 'thermal' and
            (rgb[1], rgb[3]) == (ir[1], ir[3]), 'Source RGB/IR semantic pairing differs')
    require(PureWindowsPath(frame['rgb']).is_absolute() and
            PureWindowsPath(frame['thermal']).is_absolute(), 'Absolute input paths required')
    camera, index = rgb[1], int(rgb[3])
    require(camera == ('left' if index % 2 == 0 else 'right'), 'Camera/index disagreement')
    require(math.isclose(frame['timestamp'], index / 736, abs_tol=1e-12, rel_tol=0),
            'Unexpected source timestamp')
    return camera, index


def permute_manifest(original):
    require((original['width'], original['height']) == (320, 240), 'Resolution changed')
    require(len(original['train']) == 644 and len(original['test']) == 92, 'Split changed')
    identities = {subset: [frame_identity(frame) for frame in original[subset]]
                  for subset in ('train', 'test')}
    for subset in ('train', 'test'):
        expected = [i for i in range(736) if ((i % 16 in (6, 9)) == (subset == 'test'))]
        require([item[1] for item in identities[subset]] == expected,
                f'{subset} order/IDs differ from the frozen validation split')
    groups = {camera: [i for i, item in enumerate(identities['train']) if item[0] == camera]
              for camera in ('left', 'right')}
    require(all(len(indices) == 322 for indices in groups.values()), 'Expected 322 per camera')
    assigned = list(range(644))
    ranks = {}
    for camera, indices in groups.items():
        for rank, index in enumerate(indices):
            assigned[index] = indices[(rank + 161) % 322]
            ranks[index] = rank
    require(sorted(assigned) == list(range(644)), 'Mapping is not bijective')
    require(all(i != j and assigned[j] == i for i, j in enumerate(assigned)),
            'Expected a fixed-point-free half-cycle involution')
    transformed = copy.deepcopy(original)
    rows = []
    for source_row, target_row in enumerate(assigned):
        frame, target = original['train'][source_row], original['train'][target_row]
        camera, source_id = identities['train'][source_row]
        target_camera, target_id = identities['train'][target_row]
        offset = (target['timestamp'] - frame['timestamp']) % 1.0
        require(camera == target_camera and (target_id - source_id) % 736 == 368,
                'Mapping changed camera or original-ID half-cycle')
        require(math.isclose(offset, .5, abs_tol=1e-12, rel_tol=0), 'Time offset is not .5 mod 1')
        transformed['train'][source_row]['thermal'] = target['thermal']
        rows.append(dict(source_row=source_row, target_train_row=target_row,
                         camera=camera, source_camera_rank=ranks[source_row],
                         target_camera_rank=ranks[target_row], source_original_id=source_id,
                         target_original_id=target_id, source_timestamp=frame['timestamp'],
                         target_timestamp=target['timestamp'], time_offset_mod1=offset,
                         rgb=frame['rgb'], original_thermal=frame['thermal'],
                         assigned_thermal=target['thermal'],
                         source_target_pose_differs=frame['c2w'] != target['c2w']))
    require(transformed['test'] == original['test'], 'Validation metadata changed')
    for before, after in zip(original['train'], transformed['train']):
        require({k: v for k, v in before.items() if k != 'thermal'} ==
                {k: v for k, v in after.items() if k != 'thermal'}, 'Non-IR field changed')
    require(sorted(f['thermal'] for f in transformed['train']) ==
            sorted(f['thermal'] for f in original['train']), 'IR target multiset changed')
    return transformed, rows


def configuration_bytes(source_name, target_name):
    content = (ROOT / 'configs' / f'{source_name}.yaml').read_bytes()
    substitutions = ((f'  MODEL_NAME: {source_name}', f'  MODEL_NAME: {target_name}'),
                     (f'  PATH: {SOURCE.as_posix()}', f'  PATH: {DESTINATION.as_posix()}'))
    for old, new in substitutions:
        require(content.count(old.encode()) == 1, f'Expected exactly one config entry: {old}')
        content = content.replace(old.encode(), new.encode())
    return content


def prepare_configs():
    outputs = [(ROOT / 'configs' / f'{target}.yaml', configuration_bytes(source, target))
               for source, target in CONFIG_PAIRS]
    require(all(not path.exists() for path, _ in outputs), 'A wrong-time config already exists')
    for path, content in outputs:
        with path.open('xb') as stream:
            stream.write(content)
    print('Created three configs; dataset and mapping audit were not generated.')


def prepare_dataset():
    require(not DESTINATION.exists() and not AUDIT.exists(), 'Refusing to overwrite dataset/audit')
    config_hashes = {}
    for source, target in CONFIG_PAIRS:
        path = ROOT / 'configs' / f'{target}.yaml'
        require(path.read_bytes() == configuration_bytes(source, target),
                f'Config differs beyond name/data path: {path}')
        config_hashes[target] = dict(source=source,
                                    source_sha256=hash_file(ROOT / 'configs' / f'{source}.yaml'),
                                    output_sha256=hash_file(path))
    source_manifest_bytes = (SOURCE / 'alignment.json').read_bytes()
    original = json.loads(source_manifest_bytes)
    transformed, rows = permute_manifest(original)
    train_paths = [Path(frame['thermal']).resolve() for frame in original['train']]
    test_paths = {Path(frame['thermal']).resolve() for frame in original['test']}
    require(len(set(train_paths)) == 644 and not set(train_paths).intersection(test_paths),
            'Optimization IR paths duplicate or overlap validation')
    # Only these 644 optimization-side image files are opened, for hashes/header checks.
    ir_hashes = [dict(train_row=i, path=path.as_posix(), bytes=path.stat().st_size,
                      sha256=hash_file(path, png_shape=(320, 240)))
                 for i, path in enumerate(train_paths)]
    for row in rows:
        row['original_ir_sha256'] = ir_hashes[row['source_row']]['sha256']
        row['assigned_ir_sha256'] = ir_hashes[row['target_train_row']]['sha256']
    source_ply = SOURCE / 'points3d.ply'
    ply_sha256 = hash_file(source_ply)
    manifest_bytes = (json.dumps(transformed, indent=2, allow_nan=False) + '\n').encode()
    source_hashes = {str(path.relative_to(ROOT)).replace('\\', '/'): hash_file(path) for path in (
        Path(__file__).resolve(), PROTOCOL, ROOT / 'reports/PROTOCOL_05_IR_BATCH.md',
        ROOT / 'src/Datasets/DTGAligned.py', ROOT / 'src/Methods/FasterGS4D/Thermal.py',
        ROOT / 'src/Methods/FasterGS4D/ThermalBatch.py',
        ROOT / 'src/Methods/FasterGS4D/StructureGuidance.py')}
    require((SOURCE / 'alignment.json').read_bytes() == source_manifest_bytes,
            'Source manifest changed during preparation')
    DESTINATION.mkdir()
    with (DESTINATION / 'alignment.json').open('xb') as stream:
        stream.write(manifest_bytes)
    with source_ply.open('rb') as source_stream, (DESTINATION / 'points3d.ply').open('xb') as output:
        shutil.copyfileobj(source_stream, output)
    require(hash_file(DESTINATION / 'points3d.ply') == ply_sha256 == hash_file(source_ply),
            'PLY copy/source changed')
    require(hash_file(DESTINATION / 'alignment.json') == digest_bytes(manifest_bytes),
            'Output manifest changed')
    audit = dict(status='prepared_not_activated', source=SOURCE.as_posix(),
                 destination=DESTINATION.as_posix(), train_count=644, validation_count=92,
                 mapping='within-camera rank j -> (j+161)%322',
                 source_manifest_sha256=digest_bytes(source_manifest_bytes),
                 output_manifest_sha256=digest_bytes(manifest_bytes),
                 validation_metadata_sha256=canonical_digest(original['test']),
                 output_validation_metadata_sha256=canonical_digest(transformed['test']),
                 source_ply_sha256=ply_sha256, output_ply_sha256=ply_sha256,
                 config_hashes=config_hashes, source_hashes=source_hashes,
                 proofs=dict(bijection=True, no_fixed_points=True, same_camera=True,
                             involution=True, original_id_offset_mod736=368,
                             timestamp_offset_mod1=.5, only_train_thermal_changed=True,
                             validation_metadata_unchanged=True, ir_multiset_unchanged=True,
                             different_pose_pairs=sum(r['source_target_pose_differs'] for r in rows)),
                 image_access=dict(train_ir_files_hashed=644, train_ir_headers_checked=644,
                                   rgb_images_opened=0, validation_images_opened=0,
                                   official_test_images_opened=0, image_decodes=0),
                 training_audit_note='frame_idx stays the source row; semantic target is rows[source_row].target_train_row',
                 train_ir_files=ir_hashes, rows=rows)
    with AUDIT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('Prepared fixed wrong-time manifest, identical PLY and audit; no training activated.')


def self_test():
    metadata = dict(width=320, height=240, train=[], test=[])
    for index in range(736):
        camera = 'left' if index % 2 == 0 else 'right'
        prefix = f'E:/synthetic/Hair_dryer_dark_{camera}'
        frame = dict(rgb=f'{prefix}_rgb_{index:04d}.png',
                     thermal=f'{prefix}_thermal_{index:04d}.png', timestamp=index / 736,
                     focal=500., c2w=[[1, 0, 0, index], [0, 1, 0, 0],
                                     [0, 0, 1, 0], [0, 0, 0, 1]])
        metadata['test' if index % 16 in (6, 9) else 'train'].append(frame)
    original = copy.deepcopy(metadata)
    transformed, rows = permute_manifest(metadata)
    require(metadata == original and transformed['test'] == original['test'], 'Mutation in self-test')
    require(rows[0]['target_original_id'] == 368 and rows[322]['target_original_id'] == 0,
            'Half-cycle boundary check failed')
    require(len({r['target_train_row'] for r in rows}) == 644, 'Permutation test failed')
    print('In-memory mapping/self-test passed; no input images read and no files written.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--self-test', action='store_true')
    action.add_argument('--configs-only', action='store_true')
    action.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.configs_only:
        prepare_configs()
    else:
        prepare_dataset()


if __name__ == '__main__':
    main()
