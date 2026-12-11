"""Test one-pass consensus rendering and byte-preserving native ZIP export using tiny synthetic checkpoints."""
import io
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deployment"))
import render_gaussian_ir_consensus as consensus
import numpy as np


def atom(value):
    """Protocol-2 literals needed to describe the synthetic PyTorch storage references."""
    if isinstance(value, str):
        raw = value.encode("ascii")
        return b"X" + struct.pack("<I", len(raw)) + raw
    if isinstance(value, int):
        return b"J" + struct.pack("<i", value)
    return b"(" + b"".join(atom(v) for v in value) + b"t"


class StreamingBuffer(io.BytesIO):
    def seek(self, *args):
        raise io.UnsupportedOperation("streaming ZIP uses data descriptors")


def synthetic_checkpoint(path, streaming):
    n = 8
    rng = np.random.default_rng(21)
    rotation = np.zeros((n, 4), np.float32)
    rotation[:, 0] = 1
    xyz = rng.normal(0, .08, size=(n, 3)).astype(np.float32)
    xyz[:, 2] += 2
    arrays = dict(_spatial_means=xyz, _temporal_means=np.zeros((n, 1), np.float32),
                  _sh_coefficients_0=rng.uniform(-2.3, 1, (n, 1, 3)).astype(np.float32),
                  _sh_coefficients_rest=rng.normal(0, .1, (n, 3, 3)).astype(np.float32),
                  thermal_dc=rng.uniform(-1, 1, (n, 1, 3)).astype(np.float32),
                  _spatial_scales=np.full((n, 3), -3, np.float32), _temporal_scales=np.zeros((n, 1), np.float32),
                  _left_isoclinic_rotations=rotation, _right_isoclinic_rotations=rotation,
                  _opacities=np.ones((n, 1), np.float32))
    items = []
    raw = StreamingBuffer() if streaming else io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        for key, (name, v) in enumerate(arrays.items()):
            archive.writestr(f"final/data/{key}", v.tobytes())
            storage = (b"(" + atom("storage") + b"ctorch\nFloatStorage\n" + atom(str(key)) + atom("cuda:0")
                       + atom(v.size) + b"tQ")
            arguments = (b"(" + storage + atom(0) + atom(v.shape) + atom(tuple(s//4 for s in v.strides))
                         + b"\x89Nt")
            items.append(atom("gaussians."+name) + b"ctorch._utils\n_rebuild_tensor_v2\n" + arguments + b"R")
        metadata = (b"\x80\x02}(" + atom("SH_DEGREE") + atom(1) + atom("model_state_dict")
                    + b"}(" + b"".join(items) + b"uu.")
        archive.writestr("final/data.pkl", metadata)
        archive.writestr("final/byteorder", b"little")
        archive.writestr("final/version", b"3\n")
        archive.writestr("final/.data/serialization_id", b"synthetic-native-format-test")
    path.write_bytes(raw.getvalue())


def check(directory, streaming):
    src = directory / "source.pt"
    synthetic_checkpoint(src, streaming)
    source_hash = consensus.sha(src)
    model = consensus.geometry.load_model(src, source_hash)
    weights = directory / "weights"
    weights.mkdir()
    digests = {}
    for arm, offset in zip(consensus.ARMS, (0., -.25, .75, -1.5), strict=True):
        path = weights / f"{arm}.npz"
        np.savez_compressed(path, delta_sh0=np.full_like(model["sh0"], offset))
        digests[arm] = consensus.sha(path)
    try:
        consensus.load_updates(model, weights, dict(digests, candidate="bad"))
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong candidate NPZ hash accepted")
    models = consensus.load_updates(model, weights, digests)
    row = dict(timestamp=.25, c2w=np.eye(4).tolist(), focal=140.)
    with patch.object(consensus.renderer, "project", wraps=consensus.renderer.project) as projection, \
         patch.object(consensus, "blend", wraps=consensus.blend) as compositor:
        results, points = consensus.render_groups(models, row)
        assert projection.call_count == compositor.call_count == 1 and points == len(model["sh0"])
        projection.reset_mock()
        compositor.reset_mock()
    for group in consensus.GROUPS:
        separate, _, _ = consensus.renderer.render_view(models[group], row)
        np.testing.assert_array_equal(results[group], separate)
    assert np.max(np.abs(results["candidate"] - results["cpu_base"])) > .01
    np.testing.assert_array_equal(results["uniform_update"], results["cpu_base"])
    dst = directory / "candidate/checkpoints/final.pt"
    verified = consensus.export_candidate(src, source_hash, models["candidate"]["sh0"], dst)
    assert verified["sha256"] == consensus.sha(dst) and consensus.sha(src) == source_hash
    after = consensus.geometry.load_model(dst, verified["sha256"])
    for name, value in model.items():
        reference = models["candidate"]["sh0"] if name == "sh0" else value
        np.testing.assert_array_equal(after[name], reference)
    # Bytewise diff includes ZIP alignment, descriptors and central metadata outside all member data.
    a, b = np.frombuffer(src.read_bytes(), np.uint8), np.frombuffer(dst.read_bytes(), np.uint8)
    permitted = np.zeros(len(a), bool)
    first = verified["sh0_payload_offset"]
    permitted[first:first+model["sh0"].nbytes] = True
    for pos in verified["sh0_crc_offsets"]:
        permitted[pos:pos+4] = True
    assert np.any(a != b) and np.array_equal(a[~permitted], b[~permitted])
    del after, models, model
    print(f"descriptor={streaming}: five renders exactly equal, {len(verified['member_sha256'])} members verified")


if __name__ == "__main__":
    for stream in (False, True):
        with tempfile.TemporaryDirectory() as root:
            check(Path(root), stream)
    assert "torch" not in sys.modules
