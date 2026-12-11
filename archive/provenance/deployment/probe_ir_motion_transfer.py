"""Check whether independently stable IR tracks preserve dark RGB patches.

This uses optimization frames only and measures consistency, not known motion
accuracy, held-out rendering, or a beneficial training intervention.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from probe_rgb_ir_tracks import ROOT, OUT, DATA, read_pair, ncc, inside, stats, sha


def patch_std(image, points):
    result = np.full(len(points), np.nan)
    for j in np.flatnonzero(inside(points)):
        result[j] = cv2.getRectSubPix(image, (9, 9), tuple(points[j].astype(float))).std()
    return result


def paired_summary(rows):
    if not rows:
        return dict(observations=0)
    a = np.array([[r[k] for k in ['ir_ncc', 'rgb_ncc', 'stationary_ncc', 'rgb_visible', 'pixel_disagreement']] for r in rows])
    tracks = {}
    for r in rows:
        tracks.setdefault((r['clip'], r['track']), []).append(r['ir_ncc']-r['rgb_ncc'])
    return dict(observations=len(rows), tracks=len(tracks),
        ir_rgb_patch_ncc=stats(a[:, 0]), rgb_rgb_patch_ncc=stats(a[:, 1]), stationary_rgb_patch_ncc=stats(a[:, 2]),
        paired_ir_minus_rgb_ncc=stats(a[:, 0]-a[:, 1]), paired_ir_minus_stationary_ncc=stats(a[:, 0]-a[:, 2]),
        fraction_ir_better_than_rgb=float(np.mean(a[:, 0] > a[:, 1])),
        fraction_ir_better_than_stationary=float(np.mean(a[:, 0] > a[:, 2])),
        rgb_visible_fraction=float(a[:, 3].mean()), rgb_ir_pixel_disagreement=stats(a[:, 4]),
        median_per_track_ir_minus_rgb_ncc=stats([np.median(x) for x in tracks.values()]))


def main():
    cv2.setNumThreads(1)
    source = OUT/'tracking_coverage_v2'
    protocol = json.loads((source/'protocol.json').read_text())
    assert protocol['status']=='complete' and not protocol['official_test_or_main_validation_images_used']
    frames = json.loads((DATA/'transforms_train.json').read_text())['frames']
    allowed = set(json.loads((OUT/'registration_alltrain_v1/protocol.json').read_text())['allowed_indices'])
    affines = np.array(json.loads((OUT/'observation_calibration.json').read_text())['rgb_to_ir_pixel_center_affines'])
    rows, clip_counts = [], []
    canvas = Image.new('RGB', (1184, 245*8), '#171c26')
    draw = ImageDraw.Draw(canvas)
    for clip_number, path in enumerate(sorted(source.glob('*.npz'))):
        z = np.load(path)
        indices, tr, ti = z['indices'], z['rgb'], z['ir']
        assert set(indices.tolist()) <= allowed
        assert all(not 24 <= round(frames[i]['time']*735)%64 < 32 for i in indices)
        transferred = []
        for k, i in enumerate(indices):
            inv = cv2.invertAffineTransform(affines[i])
            transferred.append((ti[k]+.5)@inv[:, :2].T+inv[:, 2]-.5)
        transferred = np.array(transferred, dtype=np.float32)
        # Coverage seeds use this map exactly. Guard against an origin mismatch.
        assert np.max(np.abs(transferred[0]-tr[0])) < 1e-4
        pairs = [read_pair(frames[i]) for i in indices]
        gray = [cv2.cvtColor(p[1], cv2.COLOR_RGB2GRAY) for p in pairs]
        raw_luma = cv2.cvtColor(pairs[0][0], cv2.COLOR_RGB2GRAY)
        texture = patch_std(raw_luma, tr[0])
        ir_only = z['ir_local_pass'] & ~z['rgb_local_pass'] & z['dark']
        clip_counts.append(dict(clip=path.stem, dark=int(z['dark'].sum()),
                               ir_only_dark=int(ir_only.sum()), ir_only_dark_textured=int((ir_only & (texture>=2)).sum())))
        for k in range(1, len(indices)):
            ir_score = ncc(gray[0], gray[k], tr[0], transferred[k])
            rgb_score = ncc(gray[0], gray[k], tr[0], tr[k])
            stationary = ncc(gray[0], gray[k], tr[0], tr[0])
            valid = z['ir_visible'][k] & z['ir_reverse_visible'][k] & inside(transferred[k]) & inside(tr[k])
            valid &= np.isfinite(ir_score) & np.isfinite(rgb_score) & np.isfinite(stationary)
            for j in np.flatnonzero(valid & z['dark']):
                rows.append(dict(clip=path.stem, frame=int(indices[k]), track=int(j),
                    ir_local_pass=bool(z['ir_local_pass'][j]), rgb_local_pass=bool(z['rgb_local_pass'][j]),
                    source_patch_std=float(texture[j]), seed_kind=int(z['seed_kind'][j]),
                    ir_ncc=float(ir_score[j]), rgb_ncc=float(rgb_score[j]), stationary_ncc=float(stationary[j]),
                    rgb_visible=bool(z['rgb_visible'][k, j]),
                    pixel_disagreement=float(np.linalg.norm(transferred[k, j]-tr[k, j]))))
        # Visualize every IR-only dark seed, including textureless/failing transfers.
        selections = np.flatnonzero(ir_only)
        for col, (image, point_set) in enumerate([(pairs[0][1], tr[0]), (pairs[0][2], ti[0]),
                                                (pairs[-1][1], tr[-1]), (pairs[-1][1], transferred[-1])]):
            im = image.copy()
            for j in selections:
                color = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[j*31%180, 200, 255]]]), cv2.COLOR_HSV2RGB)[0,0])
                if inside(point_set[j], 1):
                    p = tuple(np.rint(point_set[j]).astype(int))
                    cv2.circle(im, p, 2, color, -1)
                    if col in [0, 3]:
                        cv2.putText(im, str(j), p, cv2.FONT_HERSHEY_PLAIN, .65, color, 1, cv2.LINE_AA)
            canvas.paste(Image.fromarray(im), (296*col, 245*clip_number+22))
        for col, label in enumerate(['Start RGB / IR-only dark seeds', 'Start IR / same seeds', 'End RGB / RGB tracker', 'End RGB / transferred IR tracker']):
            draw.text((296*col+3, 245*clip_number+4), label, fill='white')
        draw.text((5, 245*clip_number+233), f'{path.stem}: {len(selections)} IR-only locally consistent dark seeds. Colors identify seeds; correctness is not established.', fill='white')
    filters = dict(all_dark=lambda r:True,
                   ir_only_dark=lambda r:r['ir_local_pass'] and not r['rgb_local_pass'],
                   ir_only_dark_textured=lambda r:r['ir_local_pass'] and not r['rgb_local_pass'] and r['source_patch_std']>=2,
                   both_local_dark=lambda r:r['ir_local_pass'] and r['rgb_local_pass'])
    summary = {name:paired_summary([r for r in rows if keep(r)]) for name,keep in filters.items()}
    result = dict(official_test_or_main_validation_images_used=False,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__), ROOT/'deployment/probe_rgb_ir_tracks.py', source/'protocol.json', OUT/'observation_calibration.json']},
        track_archive_sha256={p.name:sha(p) for p in source.glob('*.npz')},
        method='Map independently predicted IR trajectories back to RGB with the fixed train-only affine observation model. Compare 9x9 RGB-gamma patch NCC at transferred IR, RGB-tracker and stationary positions on identical valid observations. Exclude the source anchor. Report the fixed dark mask, IR-only locally passing tracks, and the source-patch std>=2/255 subset.',
        caveat='This is a photometric consistency diagnostic on optimization images, not tracking ground truth or held-out reconstruction. Sensor-map error, occlusion, non-Lambertian changes and thermal feature motion can cause disagreement. RGB tracking also uses target RGB images; this is not a test of prediction at unseen times. Correlated observations are not independent samples.',
        clip_counts=clip_counts, summary=summary, observations=rows)
    (OUT/'ir_motion_transfer.json').write_text(json.dumps(result, indent=2))
    canvas.save(OUT/'ir_motion_transfer.jpg', quality=94)
    print(json.dumps(dict(clip_counts=clip_counts, summary=summary), indent=2))


if __name__=='__main__':
    main()
