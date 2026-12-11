"""Exercise center-update exports, independent projections and frame receipts using a synthetic native ZIP."""
import argparse
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
import render_gaussian_center_update as run
import evaluate_temporal_anchor_filter as light
import evaluate_thermal_radiance_lpips as perceptual
import numpy as np
from PIL import Image


def checkpoint(path):
    """Encode the tensor/storage subset of the PyTorch ZIP format, without loading Torch."""
    means = np.array([[.03, .01, 1.95], [.03, .01, 1.97], [.12, -.02, .205]], dtype=np.float32)
    n = len(means)
    zero = lambda *dims: np.zeros((n, *dims), dtype=np.float32)
    q = zero(4)
    q[:, 0] = 1
    degree1 = np.linspace(-1.0, 1.6, n*9, dtype=np.float32).reshape(n, 3, 3)
    colors = np.array([[.6, -.4, .2], [-.7, 1.0, .1], [.3, .1, .2]], dtype=np.float32)[:, None, :]
    tensors = {"_spatial_means": means, "_temporal_means": zero(1), "_sh_coefficients_0": colors,
               "_sh_coefficients_rest": degree1, "thermal_dc": zero(1, 3),
               "_spatial_scales": zero(3) + np.float32(-3.5), "_temporal_scales": zero(1),
               "_left_isoclinic_rotations": q, "_right_isoclinic_rotations": q, "_opacities": zero(1) + 1.5}

    def fragment(obj):
        return pickle.dumps(obj, protocol=2)[2:-1]

    class StreamingBytes(io.BytesIO):
        def seek(self, *args):
            raise io.UnsupportedOperation("Streaming ZIP with data descriptors")

    data = StreamingBytes()
    header = bytearray(b"\x80\x02}(" + fragment("SH_DEGREE") + fragment(1) + fragment("model_state_dict") + b"}(")
    with zipfile.ZipFile(data, "w") as z:
        for i, (name, arr) in enumerate(tensors.items()):
            header += fragment("gaussians." + name) + b"ctorch._utils\n_rebuild_tensor_v2\n(("
            header += fragment("storage") + b"ctorch\nFloatStorage\n" + fragment(str(i))
            header += fragment("cpu") + fragment(arr.size) + b"tQ" + fragment(0) + fragment(arr.shape)
            header += fragment(tuple(v // 4 for v in arr.strides) if name != "_sh_coefficients_0" else (3, 3, 1))
            header += b"\x89NtR"
            z.writestr(f"final/data/{i}", arr.tobytes())
        z.writestr("final/data.pkl", header + b"uu.")
        z.writestr("final/byteorder", b"little")
        z.writestr("final/version", b"3\n")
    path.write_bytes(data.getvalue())
    return tensors


def dense_reference(tensors, means):
    """Independent FP64 pinhole Jacobian, SH degree 1 and full-image Gaussian compositor."""
    height, width, focal = 240, 320, 40.
    yy, xx = np.mgrid[:height, :width] + .5
    image = np.zeros((height, width, 3))
    t = np.ones((height, width))
    used = []
    for i in np.argsort(means[:, 2], kind="stable"):
        x, y, z = means[i].astype(np.float64)
        if not .2 <= z <= 100:
            continue
        used.append(int(i))
        proj = np.array([x/z, y/z]) * focal + [width/2, height/2]
        j = focal / z * np.array([[1, 0, -x/z], [0, 1, -y/z]])
        variance = np.diag(np.exp(2 * tensors["_spatial_scales"][i].astype(np.float64)))
        precision = np.linalg.inv(j @ variance @ j.T + .3 * np.eye(2))
        xy = np.stack([xx-proj[0], yy-proj[1]], axis=2)
        exponent = np.einsum("...i,ij,...j->...", xy, precision, xy)
        amp = 1 / (1 + np.exp(-float(tensors["_opacities"][i, 0])))
        alpha = amp * np.exp(-.5 * exponent)
        alpha[(alpha < 1/255) | (t < 1e-4)] = 0
        dx, dy, dz = means[i].astype(np.float64) / np.linalg.norm(means[i].astype(np.float64))
        coefficients = .48860251190291987 * np.array([-dy, dz, -dx])
        rgb = np.maximum(0, .5 + .28209479177387814*tensors["_sh_coefficients_0"][i, 0]
                         + coefficients @ tensors["_sh_coefficients_rest"][i])
        image += (t * alpha)[:, :, None] * rgb
        t *= 1-alpha
    return np.clip(image, 0, 1), used


def verify():
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        area = Path(tmp)
        source = area / "base.pt"
        tensors = checkpoint(source)
        original = tensors["_spatial_means"]
        deltas = {arm: np.zeros_like(original) for arm in run.ARMS}
        deltas["candidate"][:, 2] = [.06, 0, -.015]
        deltas["candidate"][0, 0] = .03
        deltas["wrongtime"][1, :2] = [-.035, .015]
        deltas["rgb_only"][0, 1] = -.04
        weights = area / "weights"
        weights.mkdir()
        for arm, delta in deltas.items():
            np.savez(weights / (arm + ".npz"), delta_means=delta)
        sha_weights = {a: run.sha(weights / (a + ".npz")) for a in deltas}
        base_sha = run.sha(source)
        base = run.geometry.load_model(source, base_sha)
        models = run.load_updates(base, weights, sha_weights)
        row = dict(c2w=np.eye(4).tolist(), timestamp=0., focal=40., rgb="synthetic.png")
        pngs, counts = run.render_groups(models, row)
        errors, orders = {}, {}
        for group, image in pngs.items():
            means = original if group == "cpu_base" else original + deltas[group]
            expected, order = dense_reference(tensors, means)
            errors[group] = float(np.max(np.abs(expected - image)))
            orders[group] = order
            assert errors[group] < 5e-6 and counts[group] == len(order)
        assert orders["candidate"] == [1, 0] and orders["cpu_base"] == [2, 0, 1]
        assert not np.array_equal(pngs["candidate"], pngs["cpu_base"])
        native = area / "native"
        native.mkdir()
        ref, _ = dense_reference(tensors, original)
        Image.fromarray(run.renderer.to_png_codes(ref)).save(native / "00000.png")
        args = SimpleNamespace(split="seed0", fit_receipt=area / "training.json", weights=weights,
                               out=area / "out", pred_root=area / "pred")
        manifest = area / "alignment.json"
        manifest.write_text(json.dumps({"test": [row]}))
        fit = dict(split="seed0", status="complete", checkpoint_path=str(source), checkpoint_sha256=base_sha,
                   manifest_path=str(manifest), manifest_sha256=run.sha(manifest), arms=list(deltas),
                   weights_dir=str(weights), weights_sha256=sha_weights, point_count=len(original))
        args.fit_receipt.write_text(json.dumps(fit))
        binding = dict(checkpoint={"path": str(source), "sha256": base_sha}, manifest=str(manifest),
                       fit_receipt_sha256=run.sha(args.fit_receipt), weights_sha256=sha_weights, sources_sha256={})
        with patch.object(run, "ROOT", area), patch.object(run.previous, "bind", return_value=(binding, [row], native)):
            assert run.run(args) == 0
        receipt = json.loads((args.out / "render.json").read_bytes())
        assert receipt["status"] == "complete" and receipt["quality_claims_allowed"]
        assert receipt["frames"][0]["native_audit"]["passed"]
        for g, h in receipt["frames"][0]["png_sha256"].items():
            assert run.sha(args.pred_root / g / "00000.png") == h
        export = receipt["candidate_checkpoint"]
        before, after = source.read_bytes(), Path(export["path"]).read_bytes()
        mask = np.zeros(len(before), bool)
        at = export["means_payload_offset"]
        mask[at:at + original.nbytes] = True
        for pos in export["means_crc_offsets"]:
            mask[pos:pos+4] = True
        assert np.array_equal(np.frombuffer(before, np.uint8)[~mask], np.frombuffer(after, np.uint8)[~mask])
        assert before != after and export["load_model_means_equal"]
        reloaded = run.geometry.load_model(export["path"], export["sha256"])
        for k in base:
            expected = models["candidate"]["means"] if k == "means" else base[k]
            assert np.array_equal(reloaded[k], expected)
        # Exercise the shared evaluators' method and split admission using only fabricated hashes.
        gate_counts = {}
        for split in ("seed0", "official"):
            third = "val_uniform" if split == "seed0" else "dtg"
            groups = ("identity", "val_rgb", third, *light.METHOD_ARMS["gaussian_center_update"])
            table = {g: {"full": {"PSNR": 30.}, "regions": {light.ROI: {"gradient_MAE": float(g != "candidate")}}}
                     for g in groups}
            gates = light.stage_conditions("gaussian_center_update", table)
            assert len(gates) == 13 and all(gates.values())
            folder = area / split
            folder.mkdir()
            n = 92 if split == "seed0" else 736
            hashes = {k: {f"{i:05d}.png": "a"*64 for i in range(n)} for k in ("gt", "thermal", *groups)}
            inputs = folder / "inputs.json"
            inputs.write_text(json.dumps(dict(method="gaussian_center_update", split=split,
                                              folders={k: str(area/k) for k in hashes}, png_sha256=hashes)))
            (folder / "result.json").write_text(json.dumps(dict(method="gaussian_center_update", split=split,
                  inputs_sha256=run.sha(inputs), stage_gates=gates, stage_all_pass=True)))
            *_, registered, guardrails = perceptual.bind(inputs, folder/"perceptual")
            assert set(registered) == set(groups) and len(guardrails) == 6 and "curvature_only" in guardrails
            gate_counts[split] = dict(groups=len(groups), lightweight=len(gates), vgg=len(guardrails))
        del models, reloaded, base, expected
        return dict(scope="Synthetic tensors, one identity pinhole camera, three primitives, no scene data",
                    max_abs_rgb_difference_from_dense_fp64=errors, depth_order=orders, native_audit=receipt["frames"][0]["native_audit"],
                    native_member_count=len(export["member_sha256"]), count_crc_offsets=len(export["means_crc_offsets"]),
                    nonpayload_bytes_unchanged=True, reloaded_model_matches=True, gate_counts=gate_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify()
    result["source_sha256"] = {p.name: run.sha(p) for p in (Path(__file__), Path(run.__file__), Path(run.previous.__file__),
                               Path(light.__file__), Path(perceptual.__file__))}
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result, indent=2))
