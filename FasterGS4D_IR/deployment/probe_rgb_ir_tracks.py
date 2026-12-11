"""Train-only CoTracker feasibility, never a tracking-ground-truth or RGB-quality test.

The RGB and IR trackers run independently from existing RoMa correspondences.
Visibility, reverse tracking, cross-sensor closure, photometry and LK agreement
are complementary diagnostics. None independently establishes correct motion.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/thermal_v2'
DATA = ROOT / 'dataset/dtg_prepared/HairDryerDark'
VENDOR = ROOT / 'resources/CoTracker_reference'
REVISION = '82e02e8029753ad4ef13cf06be7f4fc5facdda4d'
WEIGHT_HASH = '2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834'
WEIGHT = ROOT / '.cache/torch/hub/checkpoints/cotracker3_scaled_offline.pth'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(count=int(values.size), median=float(np.median(values)) if values.size else None,
                mean=float(values.mean()) if values.size else None,
                p90=float(np.quantile(values, .9)) if values.size else None)


def inside(p, margin=5):
    return ((p >= [margin, margin]) & (p <= [295-margin, 215-margin])).all(-1)


def border(p):
    x, y = np.moveaxis(p, -1, 0)
    return (x < 48) | (x > 248) | (y < 20) | (y > 198)


def read_pair(frame):
    rgb = cv2.imread(str(DATA / (frame['file_path'] + '.png')))
    assert rgb is not None
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    name = Path(frame['file_path']).name.replace('_rgb_', '_thermal_')
    ir_root = ROOT / 'dataset/dtg/HairDryerDark/thermal'
    cam = json.loads((ir_root / 'camera' / (name + '.json')).read_text())
    f = cam['focal_length'] / 2
    cx, cy = np.asarray(cam['principal_point']) / 2
    K = np.array([[f, cam['skew']/2, cx], [0, f*cam['pixel_aspect_ratio'], cy], [0, 0, 1.]])
    k1, k2, k3 = cam['radial_distortion']
    ir = cv2.imread(str(ir_root / 'images/2x' / (name + '.png')))
    assert ir is not None
    ir = cv2.undistort(ir, K, np.array([k1, k2, *cam['tangential_distortion'], k3]))[12:-12, 12:-12]
    ir = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)
    gamma = np.uint8(np.round(255 * (rgb / 255) ** .55))
    return rgb, gamma, ir


def select_seeds(frame, limit, mode, ir, affine):
    if mode == 'coverage':
        assert limit >= 172, 'Keep all 108 grid cells and up to 64 IR corners'
        grid = np.array([[x, y] for y in np.linspace(8, 207, 9) for x in np.linspace(8, 287, 12)], dtype=np.float32)
        ir_grid = (grid+.5) @ affine[:, :2].T + affine[:, 2] - .5
        valid = inside(grid) & inside(ir_grid)
        rgb_points, ir_points = list(grid[valid]), list(ir_grid[valid])
        kinds = [0] * len(rgb_points)
        corners = cv2.goodFeaturesToTrack(cv2.cvtColor(ir, cv2.COLOR_RGB2GRAY), maxCorners=64,
                                          qualityLevel=.01, minDistance=8, blockSize=3)
        inverse = cv2.invertAffineTransform(affine)
        if corners is not None:
            for p_ir in corners[:, 0]:
                p_rgb = (p_ir+.5) @ inverse[:, :2].T + inverse[:, 2] - .5
                if inside(p_ir) and inside(p_rgb) and np.linalg.norm(np.array(rgb_points)-p_rgb, axis=1).min() >= 5:
                    rgb_points.append(p_rgb); ir_points.append(p_ir); kinds.append(1)
        return np.array(rgb_points, np.float32), np.array(ir_points, np.float32), np.full(len(kinds), -1.), np.array(kinds)
    with np.load(OUT / 'registration_alltrain_v1' / f'{frame:04d}.npz') as data:
        a, b = data['rgb'] - .5, data['ir'] - .5
        valid = data['inliers'] & inside(a) & inside(b)
        candidates = np.flatnonzero(valid)
        ordered = candidates[np.argsort(-data['confidence'][candidates])]
        chosen = []
        for j in ordered:
            if not chosen or np.linalg.norm(a[chosen] - a[j], axis=1).min() >= 8:
                chosen.append(int(j))
            if len(chosen) >= limit:
                break
        assert len(chosen) >= 12, (frame, len(chosen))
        return a[chosen].copy(), b[chosen].copy(), data['confidence'][chosen].copy(), np.full(len(chosen), 2)


def run_track(model, images, points):
    video = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)[None].float().cuda()
    queries = torch.from_numpy(np.c_[np.zeros(len(points)), points].astype(np.float32))[None].cuda()
    with torch.inference_mode():
        tracks, visible = model(video, queries=queries)
    result = tracks[0].cpu().numpy(), visible[0].cpu().numpy()
    del video, queries, tracks, visible
    return result


def ncc(gray_a, gray_b, a, b):
    result = np.full(len(a), np.nan)
    for j in np.flatnonzero(inside(a) & inside(b)):
        aa = cv2.getRectSubPix(gray_a, (9, 9), tuple(a[j].astype(float))).astype(np.float64).reshape(-1)
        bb = cv2.getRectSubPix(gray_b, (9, 9), tuple(b[j].astype(float))).astype(np.float64).reshape(-1)
        aa -= aa.mean(); bb -= bb.mean()
        denom = np.linalg.norm(aa) * np.linalg.norm(bb)
        if denom > 1e-6:
            result[j] = aa @ bb / denom
    return result


def independent_lk(gray_a, gray_b, points, prediction):
    p = points.astype(np.float32).reshape(-1, 1, 2)
    q, ok, error = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p, None, winSize=(21, 21), maxLevel=3)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, q, None, winSize=(21, 21), maxLevel=3)
    valid = (ok[:, 0] > 0) & (ok_back[:, 0] > 0) & (error[:, 0] < 20)
    valid &= np.linalg.norm(back[:, 0] - points, axis=1) < .75
    valid &= inside(q[:, 0])
    discrepancy = np.linalg.norm(q[:, 0] - prediction, axis=1)
    discrepancy[~valid] = np.nan
    return discrepancy


def visualize(path, indices, rgb, ir, tr, ti, accepted, closure):
    canvas = Image.new('RGB', (1184, 270), '#171c26')
    draw = ImageDraw.Draw(canvas)
    chosen = np.rint(np.linspace(0, tr.shape[1]-1, min(32, tr.shape[1]))).astype(int)
    for col, (im, tracks, endpoint) in enumerate([(rgb[0], tr, 0), (ir[0], ti, 0), (rgb[-1], tr, -1), (ir[-1], ti, -1)]):
        pic = im.copy()
        for j in chosen:
            color = (60, 240, 130) if accepted[j] else (255, 150, 55)
            point = tracks[endpoint, j]
            if inside(point, 1):
                if endpoint == -1:
                    path_points = np.rint(tracks[:, j]).astype(np.int32)
                    cv2.polylines(pic, [path_points], False, color, 1, cv2.LINE_AA)
                cv2.circle(pic, tuple(np.rint(point).astype(int)), 2, color, -1)
        canvas.paste(Image.fromarray(pic), (296*col, 27))
    labels = ['Start RGB gamma .55', 'Start IR pseudocolor', 'End RGB + track paths', 'End IR + track paths']
    for col, label in enumerate(labels):
        draw.text((296*col+5, 7), label, fill='white')
    draw.text((5, 248), f'Optimization frames {indices[0]}..{indices[-1]} (validation frames omitted). Green = diagnostic gates, orange = rejected. {accepted.sum()}/{len(accepted)} pass.', fill='white')
    canvas.save(path, quality=94)


def analyze_clip(model, indices, frames, affines, out, max_queries, seed_mode):
    start = time.perf_counter()
    pairs = [read_pair(frames[i]) for i in indices]
    raw, rgb, ir = map(list, zip(*pairs))
    seeds_r, seeds_i, confidence, seed_kind = select_seeds(indices[0], max_queries, seed_mode, ir[0], affines[indices[0]])
    tr, vr = run_track(model, rgb, seeds_r)
    ti, vi = run_track(model, ir, seeds_i)
    br, bvr = run_track(model, rgb[::-1], tr[-1])
    bi, bvi = run_track(model, ir[::-1], ti[-1])
    br, bvr, bi, bvi = br[::-1].copy(), bvr[::-1].copy(), bi[::-1].copy(), bvi[::-1].copy()
    # RoMa coordinates use half-integer centers; CoTracker/OpenCV use integers.
    mapped = np.stack([(tr[k]+.5) @ affines[i, :, :2].T + affines[i, :, 2] - .5 for k, i in enumerate(indices)])
    closure = np.linalg.norm(mapped - ti, axis=-1)
    cycle_r, cycle_i = np.linalg.norm(tr-br, axis=-1), np.linalg.norm(ti-bi, axis=-1)
    joint_visible = vr & vi & bvr & bvi & inside(tr) & inside(ti) & inside(br) & inside(bi)
    gray_r = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    gray_i = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in ir]
    nr, ni, stationary_r, stationary_i, lk_r, lk_i = [], [], [], [], [], []
    for k in range(1, len(indices)):
        nr.append(ncc(gray_r[0], gray_r[k], seeds_r, tr[k]))
        ni.append(ncc(gray_i[0], gray_i[k], seeds_i, ti[k]))
        stationary_r.append(ncc(gray_r[0], gray_r[k], seeds_r, seeds_r))
        stationary_i.append(ncc(gray_i[0], gray_i[k], seeds_i, seeds_i))
        lk_r.append(independent_lk(gray_r[0], gray_r[k], seeds_r, tr[k]))
        lk_i.append(independent_lk(gray_i[0], gray_i[k], seeds_i, ti[k]))
    nr, ni, stationary_r, stationary_i, lk_r, lk_i = map(np.asarray, [nr, ni, stationary_r, stationary_i, lk_r, lk_i])
    # Cycles exclude the final reverse anchor, which the predictor overwrites.
    # Photometric/closure gates exclude the initial forward anchor for the same reason.
    cycle_max_r, cycle_max_i = cycle_r[:-1].max(0), cycle_i[:-1].max(0)
    visible_fraction = joint_visible[1:-1].mean(0)
    closure_median = np.median(closure[1:], axis=0)
    accepted = (cycle_max_r <= 1.5) & (cycle_max_i <= 1.5) & (visible_fraction >= .8)
    accepted &= closure_median <= 3
    accepted &= (np.nanmedian(nr, axis=0) >= .6) & (np.nanmedian(ni, axis=0) >= .6)
    local_r = (cycle_max_r <= 1.5) & ((vr & bvr & inside(tr) & inside(br))[1:-1].mean(0) >= .8) & (np.nanmedian(nr, axis=0) >= .6)
    local_i = (cycle_max_i <= 1.5) & ((vi & bvi & inside(ti) & inside(bi))[1:-1].mean(0) >= .8) & (np.nanmedian(ni, axis=0) >= .6)
    sample = np.rint(seeds_r).astype(int)
    luma = raw[0][sample[:, 1], sample[:, 0]] @ np.array([.2126, .7152, .0722])
    regions = dict(all=np.ones(len(seeds_r), bool), border=border(seeds_r), center=~border(seeds_r), dark=luma <= 16,
                   grid=seed_kind==0, ir_corner=seed_kind==1, roma=seed_kind==2)
    summaries = {}
    for name, mask in regions.items():
        good = joint_visible[1:] & mask[None]
        summaries[name] = dict(seeds=int(mask.sum()), passing_gates=int((accepted & mask).sum()),
            rgb_local_pass=int((local_r & mask).sum()), ir_local_pass=int((local_i & mask).sum()),
            ir_only_local_pass=int((local_i & ~local_r & mask).sum()), rgb_only_local_pass=int((local_r & ~local_i & mask).sum()),
            joint_visibility_fraction=float(joint_visible[:, mask].mean()) if mask.any() else None,
            rgb_endpoint_motion=stats(np.linalg.norm(tr[-1]-tr[0], axis=-1)[mask]),
            rgb_reverse_max=stats(cycle_max_r[mask]), ir_reverse_max=stats(cycle_max_i[mask]),
            cross_sensor_closure=stats(closure[1:][good]), initial_cross_sensor_error=stats(closure[0, mask]),
            rgb_patch_ncc=stats(nr[good]), ir_patch_ncc=stats(ni[good]),
            rgb_stationary_patch_ncc=stats(stationary_r[good]), ir_stationary_patch_ncc=stats(stationary_i[good]),
            rgb_lk_agreement=stats(lk_r[good]), ir_lk_agreement=stats(lk_i[good]))
    per_frame = [dict(frame=i, true_time=frames[i]['time'], source_time_delta=i-indices[0],
                      valid_observations=int(joint_visible[k].sum()), cross_sensor_closure=stats(closure[k, joint_visible[k]]))
                 for k, i in enumerate(indices)]
    tag = f'{indices[0]:04d}_{indices[-1]:04d}'
    np.savez_compressed(out / (tag+'.npz'), indices=indices, times=[frames[i]['time'] for i in indices],
        rgb=tr, ir=ti, rgb_visible=vr, ir_visible=vi, rgb_reverse=br, ir_reverse=bi,
        rgb_reverse_visible=bvr, ir_reverse_visible=bvi, joint_visible=joint_visible,
        seed_confidence=confidence, seed_kind=seed_kind, closure=closure, rgb_cycle=cycle_r, ir_cycle=cycle_i,
        rgb_ncc=nr, ir_ncc=ni, rgb_stationary_ncc=stationary_r, ir_stationary_ncc=stationary_i,
        rgb_lk_error=lk_r, ir_lk_error=lk_i, gate_pass=accepted, rgb_local_pass=local_r, ir_local_pass=local_i,
        dark=luma<=16, border=border(seeds_r))
    visualize(out / (tag+'.jpg'), indices, rgb, ir, tr, ti, accepted, closure)
    row = dict(first=indices[0], last=indices[-1], indices=indices, frames=len(indices), seeds=len(seeds_r),
               elapsed_seconds=time.perf_counter()-start, summary=summaries, per_frame=per_frame)
    (out/(tag+'.json')).write_text(json.dumps(row, indent=2))
    print(json.dumps({k:v for k,v in row.items() if k not in ['per_frame', 'indices']}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    parser.add_argument('--starts', type=int, nargs='+', default=[0, 128, 320, 576])
    parser.add_argument('--rigs', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--max-queries', type=int, default=96)
    parser.add_argument('--seed-mode', choices=['roma', 'coverage'], default='roma')
    args = parser.parse_args()
    out = OUT / args.tag
    out.mkdir(exist_ok=False)
    assert subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    assert sha(WEIGHT) == WEIGHT_HASH
    source_hash = sha(Path(__file__))
    frames = json.loads((DATA/'transforms_train.json').read_text())['frames']
    allowed = set(json.loads((OUT/'registration_alltrain_v1/protocol.json').read_text())['allowed_indices'])
    assert len(allowed) == 640
    assert all(not 24 <= round(frames[i]['time']*735)%64 < 32 for i in allowed)
    clips = [[i for i in range(start+rig, start+64, 2) if i in allowed] for start in args.starts for rig in args.rigs]
    for indices in clips:
        assert all(i in allowed for i in indices) and len(indices) >= 12
        assert len({int('_right_' in frames[i]['file_path']) for i in indices}) == 1
    protocol = dict(arguments=vars(args), official_test_or_main_validation_images_used=False,
        clips=clips, source_sha256=source_hash, tracker_revision=REVISION, checkpoint_sha256=WEIGHT_HASH,
        checkpoint_url='https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth',
        model='CoTracker3 scaled offline, upstream resolution 384x512, 6 iterations, float32, eval, threshold .9',
        seeds='RoMa accepted pairs, max 96, spacing 8px' if args.seed_mode=='roma' else 'Fixed 12x9 RGB grid plus up to 64 IR corners (.01 quality, 8px spacing), paired by existing sensor affine map; >=5px deduplication, image-margin checks. No cross-modal matching confidence filter. Initial closure is zero by construction, not independent agreement. seed_kind: 0=grid, 1=IR corner, 2=RoMa; unavailable confidence=-1.',
        preprocessing='RGB gamma .55 for tracking only; original rectified IR pseudocolor. Same-rig optimization frames only. True time indices retained; omitted validation frames create nonuniform time gaps for the tracker.',
        gate_rule='Max reverse drift excluding overwritten reverse anchor <=1.5px in each modality; joint visibility >=.8 on interior frames; median mapped RGB/IR closure <=3px excluding first anchor; median 9x9 patch NCC >=.6 in each modality.',
        gate_interpretation='Predeclared feasibility gates, not validated tracking accuracy or a reconstruction metric. No scene parameter is optimized.',
        caveats=['RoMa seed matches and affine sensor maps are imperfect and not independent tracking ground truth.',
                 'Reverse tracking, cross-modal agreement and appearance consistency can share failure modes; stationary or wrong repeated-pattern tracks can pass.',
                 'RoMa-mode seeds may underrepresent dark textureless contours. Coverage-mode seed correspondence is imposed by an imperfect affine observation model, not independently matched.',
                 'A large temporal gap is compressed in the tracker input; downstream motion fitting must use actual timestamps.',
                 'No semantic dryer segmentation or calibrated thermal temperature is assumed.'],
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [DATA/'transforms_train.json', OUT/'observation_calibration.json', OUT/'registration_alltrain_v1/protocol.json']},
        torch_version=torch.__version__, device=torch.cuda.get_device_name(), status='running')
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0); cv2.setNumThreads(1); cv2.setRNGSeed(0)
    torch.set_float32_matmul_precision('highest')
    sys.path.insert(0, str(VENDOR))
    from cotracker.predictor import CoTrackerPredictor
    model = CoTrackerPredictor(checkpoint=None, window_len=60, v2=False)
    model.model.load_state_dict(torch.load(WEIGHT, map_location='cpu', weights_only=True))
    model = model.cuda().eval()
    affines = np.array(json.loads((OUT/'observation_calibration.json').read_text())['rgb_to_ir_pixel_center_affines'])
    rows = []
    for clip in clips:
        rows.append(analyze_clip(model, clip, frames, affines, out, args.max_queries, args.seed_mode))
        (out/'results.json').write_text(json.dumps(rows, indent=2))
    assert sha(Path(__file__)) == source_hash, 'Diagnostic source changed during execution'
    protocol['status'] = 'complete'
    protocol['peak_allocated_vram_mb'] = torch.cuda.max_memory_allocated()/2**20
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(json.dumps(dict(status='complete', clips=len(rows), seeds=sum(r['seeds'] for r in rows),
        passing_gates=sum(r['summary']['all']['passing_gates'] for r in rows), peak_vram_mb=protocol['peak_allocated_vram_mb'])), flush=True)


if __name__ == '__main__':
    main()
