"""Prepare an isolated native backend with lexicographic (depth, primitive ID) sorting."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'src/Methods/FasterGS4D/FasterGS4DCudaBackend'
DEST=ROOT/'.cache/StableFasterGS4DCudaBackend'
REPORT=ROOT/'reports/thermal_v2/stable_backend_v1'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(path,old,new,count=1):
    text=path.read_text()
    assert text.count(old)==count,(path,old,text.count(old))
    path.write_text(text.replace(old,new))


def main():
    assert DEST.resolve().is_relative_to((ROOT/'.cache').resolve())
    assert not DEST.exists() and not REPORT.exists(),'Keep each backend build attempt isolated'
    DEST.mkdir(parents=True);REPORT.mkdir(parents=True)
    original={}
    setup=SOURCE/'setup.py';shutil.copy2(setup,DEST/'setup.py');original[str(setup.relative_to(ROOT))]=digest(setup)
    core=SOURCE/'FasterGS4DCudaBackend';target=DEST/'StableFasterGS4DCudaBackend'
    for path in sorted(core.rglob('*')):
        if not path.is_file() or path.suffix not in {'.py','.h','.cuh','.cpp','.cu'}:continue
        relative=path.relative_to(core);out=target/relative
        out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,out)
        original[str(path.relative_to(ROOT))]=digest(path)
    # The installed package is a separate namespace, not a replacement of the
    # frozen FasterGS4DCudaBackend used by active training processes.
    for name in ['rasterization.py','adam.py']:
        replace(target/'torch_bindings'/name,'from FasterGS4DCudaBackend import _C','from StableFasterGS4DCudaBackend import _C')
    buffers=target/'rasterization/include/buffer_utils.h'
    replace(buffers,'cub::DoubleBuffer<uint> depth_keys;','cub::DoubleBuffer<uint64_t> depth_keys;')
    replace(buffers,'uint* depth_keys_current;','uint64_t* depth_keys_current;')
    replace(buffers,'uint* depth_keys_alternate;','uint64_t* depth_keys_alternate;')
    replace(buffers,'buffers.depth_keys = cub::DoubleBuffer<uint>','buffers.depth_keys = cub::DoubleBuffer<uint64_t>')
    kernels=target/'rasterization/include/kernels_forward.cuh'
    replace(kernels,'uint* __restrict__ primitive_depth_keys,','uint64_t* __restrict__ primitive_depth_keys,')
    replace(kernels,'const uint depth_key = __float_as_uint(depth);',
        'const uint64_t depth_key = (static_cast<uint64_t>(__float_as_uint(depth)) << 32) | static_cast<uint64_t>(primitive_idx);')
    manifest=dict(format_version=1,prepared_from_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        original_source_sha256=original,
        prepared_source_sha256={str(p.relative_to(DEST)):digest(p) for p in sorted(DEST.rglob('*')) if p.is_file()},
        native_change='64-bit lexicographic key: positive float32 depth bits in high 32, unique primitive ID in low 32. Other rasterization math and flags are inherited.',
        package_namespace='StableFasterGS4DCudaBackend',isolated_install_target='.conda/stable4d_extra',
        replaces_existing_backend=False,used_in_any_training=False,
        scope='Forward ordering determinism only; atomic gradient accumulation can still vary. This is not a reconstruction-benefit experiment.')
    (REPORT/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(source=str(DEST),files=len(manifest['prepared_source_sha256']),manifest=str(REPORT/'source_manifest.json'))))


if __name__=='__main__':main()
