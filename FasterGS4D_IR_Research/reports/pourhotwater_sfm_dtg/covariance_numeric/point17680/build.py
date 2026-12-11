"""Build the isolated FP64 covariance fallback on top of the verified exact-zero adjoint."""
import difflib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pinned_native_builder", HERE.parent / "build.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
RUNTIME = builder.ROOT / ".runtime/phw_cov64"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def main():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    original = (builder.SOURCE / builder.BACKWARD).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=RUNTIME) as temporary:
        staged = Path(temporary) / "src"
        source = staged / builder.BACKWARD
        source.parent.mkdir(parents=True)
        source.write_bytes((builder.SOURCE / builder.BACKWARD).read_bytes())
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(staged.parent))
        subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", str(builder.PATCH)],
                       cwd=staged, check=True, env=env)
        first_receipt = json.loads((HERE.parent / "build.json").read_bytes())
        assert builder.sha(source) == first_receipt["patched_backward_cu_sha256"]
        text = source.read_text(encoding="utf-8")
    kernel = "__global__ void computeCov2DCUDA(int P,"
    text = replace_once(text, kernel, (HERE / "factorized.cuh").read_text(encoding="utf-8") + "\n" + kernel)
    text = replace_once(text, "const float* cov3Ds,\n\tconst float h_x", "const float* cov3Ds,\n"
                        "\tconst glm::vec3* scales, const glm::vec4* rotations, const float modifier,\n"
                        "\tconst float4* saved_conics,\n\tconst float h_x")
    text = replace_once(text, "\tconst float* cov3Ds,\n\tconst float* viewmatrix,",
                        "\tconst float* cov3Ds,\n\tconst float4* saved_conics,\n\tconst float* viewmatrix,")
    text = replace_once(text, "\t\tcov3Ds,\n\t\tfocal_x,", "\t\tcov3Ds,\n\t\tscales, rotations, scale_modifier, saved_conics,\n\t\tfocal_x,")
    assignment = "\tdL_dmeans[idx] = dL_dmean;"
    with_fallback = assignment + """

    // Positive-definite EWA covariance cannot have a nonpositive determinant.
    // det^2 overflow in FP32 also erases a real gradient. For ordinary finite
    // rows the entire original FP32 adjoint above is returned unchanged.
    bool failed = !(denom > 0.0f) || !isfinite(denom) || denom2inv == 0.0f
        || !isfinite(dL_dmean.x) || !isfinite(dL_dmean.y) || !isfinite(dL_dmean.z);
    for (int i = 0; i < 6; ++i)
        failed = failed || !isfinite(dL_dcov[6 * idx + i]);
    if (failed && scales && rotations)
        factorizedCovarianceAdjoint(mean, scales[idx], rotations[idx], modifier,
            h_x, h_y, tan_fovx, tan_fovy, view_matrix, dL_dconic, saved_conics[idx], cov3D,
            dL_dmeans + idx, dL_dcov + 6 * idx);"""
    text = replace_once(text, assignment, with_fallback)
    changes = {builder.BACKWARD: (original, text)}
    for path, old, new in [
        ("cuda_rasterizer/backward.h", "\t\tconst float* cov3Ds,\n\t\tconst float* view,",
         "\t\tconst float* cov3Ds,\n\t\tconst float4* saved_conics,\n\t\tconst float* view,"),
        ("cuda_rasterizer/rasterizer_impl.cu", "\t\tcov3D_ptr,\n\t\tviewmatrix,",
         "\t\tcov3D_ptr,\n\t\tgeomState.conic_opacity,\n\t\tviewmatrix,"),
    ]:
        original = (builder.SOURCE / path).read_text(encoding="utf-8")
        changes[path] = (original, replace_once(original, old, new))
    patch = RUNTIME / "factorized.patch"
    patch.write_bytes("".join(line for path, pair in changes.items() for line in difflib.unified_diff(
        pair[0].splitlines(True), pair[1].splitlines(True), fromfile="a/"+path, tofile="b/"+path)).encode())
    native = builder.DTG / ".runtime/packages" / builder.EXTENSION
    assert builder.sha(native) == first_receipt["installed_native_sha256_before_after"]
    with tempfile.TemporaryDirectory(prefix="b", dir=RUNTIME) as temporary:
        tmp = Path(temporary)
        src = tmp / "src"
        names = builder.checkout_sources()
        for name in names:
            dst = src / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(builder.SOURCE / name, dst)
        env = builder.toolchain(tmp)
        env["GIT_CEILING_DIRECTORIES"] = str(tmp)
        subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", str(patch)], cwd=src, env=env, check=True)
        for name, (_, after) in changes.items():
            assert (src / name).read_text(encoding="utf-8") == after
        native_hashes = {name: builder.sha(builder.SOURCE / name) for name in names}
        assert all(native_hashes[k] == v for k, v in first_receipt["original_sources_sha256"].items())
        glm = {k: v for k, v in native_hashes.items() if k.startswith("third_party/glm/")}
        import hashlib
        assert hashlib.sha256(json.dumps(glm, sort_keys=True, separators=(",",":")).encode()).hexdigest() == first_receipt["glm_filename_hash_manifest_sha256"]
        modified = {k:builder.sha(src / k) for k,v in native_hashes.items() if builder.sha(src / k) != v}
        assert set(modified) == set(changes)
        wheels = tmp / "wheel"
        wheels.mkdir()
        print(f"Compiling; GPUs hidden. Log: {RUNTIME/'build.log'}", flush=True)
        with (RUNTIME / "build.log").open("wb") as log:
            subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-build-isolation", "--no-deps",
                            "--no-cache-dir", "--wheel-dir", str(wheels)], cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        wheel, = wheels.glob("*.whl")
        saved_wheel = RUNTIME / wheel.name
        shutil.copyfile(wheel, saved_wheel)
        packages = RUNTIME / "packages"
        with zipfile.ZipFile(wheel) as archive:
            for name in [builder.EXTENSION, builder.BINDING]:
                dst = packages / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(archive.read(name))
        assert builder.sha(packages / builder.BINDING) == native_hashes[builder.BINDING]
        assert builder.sha(native) == first_receipt["installed_native_sha256_before_after"]
        receipt = {k: first_receipt[k] for k in (
            "original_sources_sha256", "installed_native_sha256_before_after", "glm_files", "glm_filename_hash_manifest_sha256")}
        receipt.update(python=sys.version, nvcc=subprocess.check_output([builder.CUDA / "bin/nvcc.exe","--version"], env=env, text=True).strip(),
            msvc_tools_version=env["VCTOOLSVERSION"], arch=env["TORCH_CUDA_ARCH_LIST"], cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"],
            extension=(packages / builder.EXTENSION).relative_to(builder.ROOT).as_posix(), extension_sha256=builder.sha(packages / builder.EXTENSION),
            wheel=saved_wheel.relative_to(builder.ROOT).as_posix(), wheel_sha256=builder.sha(saved_wheel),
            modified_compilation_inputs_sha256=modified, patch_sha256=builder.sha(patch), factorized_source_sha256=builder.sha(HERE/"factorized.cuh"),
            build_script_sha256=builder.sha(Path(__file__)), zero_branch_pyd_sha256=first_receipt["extension_sha256"],
            zero_branch_patch_sha256=first_receipt["patch_sha256"])
        (HERE / "build.json").write_text(json.dumps(receipt, indent=2)+"\n",encoding="utf-8",newline="\n")
        print(packages / builder.EXTENSION, flush=True)


if __name__ == "__main__":
    main()
