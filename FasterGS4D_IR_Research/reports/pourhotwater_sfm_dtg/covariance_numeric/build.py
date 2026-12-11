"""Rebuild the pinned native DTG rasterizer with the exact-zero conic adjoint patch."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DTG = ROOT.parent / "DTG"
SOURCE = DTG / "submodules/standard-gaussian-rasterization"
RUNTIME = ROOT / ".runtime/phw_covzero"
PATCH = HERE / "zero_conic.patch"
BACKWARD = "cuda_rasterizer/backward.cu"
BINDING = "diff_gaussian_rasterization/__init__.py"
SUFFIX = f"cp{sys.version_info.major}{sys.version_info.minor}-win_amd64.pyd"
EXTENSION = f"diff_gaussian_rasterization/_C.{SUFFIX}"
CUDA = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8")
EXPECTED_BACKWARD = "068eb4b0c20af25d22f274443e3fa6e24368418f691f099183e84109faccd6f7"
EXPECTED_RASTER = "28e10387982f678b9fa81ca5e876a4a935b1180d4c45352657a394825215ed7a"
EXPECTED_NATIVE = "5d9679d416a5bbf8dd82742c6b11dc36903dbd8621863737658b4b1b2e7d205b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkout_sources():
    files = [
        SOURCE / name for name in (
            "setup.py", "ext.cpp", "rasterize_points.h", "rasterize_points.cu", "LICENSE.md", BINDING,
            "third_party/glm/copying.txt",
        )
    ]
    files.extend((SOURCE / "cuda_rasterizer").glob("*.*"))
    files.extend(path for path in (SOURCE / "third_party/glm/glm").rglob("*") if path.is_file())
    return sorted(item.relative_to(SOURCE).as_posix() for item in files)


def toolchain(temp):
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([
        vswhere, "-latest", "-version", "[17.0,18.0)", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
    ], text=True).strip()
    if not vs:
        raise RuntimeError("Visual Studio 2022 with C++ support is required")
    devcmd = Path(vs) / "Common7/Tools/VsDevCmd.bat"
    # cmd /u emits UTF-16LE for its built-in set, independent of the host code page.
    variables = subprocess.check_output(f'cmd.exe /d /u /c call "{devcmd}" -arch=x64 -host_arch=x64 >nul && set')
    env = dict(os.environ)
    for line in variables.decode("utf-16-le").splitlines():
        if line and not line.startswith("=") and "=" in line:
            key, value = line.split("=", 1)
            env[key.upper()] = value
    python = Path(sys.executable).parent
    env.update(
        DISTUTILS_USE_SDK="1", TORCH_CUDA_ARCH_LIST="8.9", MAX_JOBS="4", CUDA_VISIBLE_DEVICES="",
        CUDA_HOME=str(CUDA), CUDA_PATH=str(CUDA), TMP=str(temp), TEMP=str(temp),
        PATH=os.pathsep.join(str(item) for item in [CUDA / "bin", python, python / "Library/bin", python / "Scripts", env["PATH"]]),
        INCLUDE=os.pathsep.join(str(item) for item in [python / "Library/include", python / "Library/include/torch/csrc/api/include", env["INCLUDE"]]),
        LIB=os.pathsep.join(str(item) for item in [python / "Library/lib", env["LIB"]]),
    )
    return env


def main():
    if sys.platform != "win32":
        raise RuntimeError("Use the same Windows CUDA 12.8 / Python runtime as native DTG")
    originals = {name: sha(SOURCE / name) for name in checkout_sources()}
    native = DTG / ".runtime/packages" / EXTENSION
    if (originals[BACKWARD], originals["rasterize_points.cu"], sha(native)) != (
        EXPECTED_BACKWARD, EXPECTED_RASTER, EXPECTED_NATIVE,
    ):
        raise RuntimeError("Native sources or installed binary differ from this experiment")
    if sha(DTG / ".runtime/packages" / BINDING) != originals[BINDING]:
        raise RuntimeError("DTG installed Python bindings differ from the original source")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="b", dir=RUNTIME) as directory:
        temp = Path(directory)
        stage = temp / "src"
        for name in originals:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, target)
        env = toolchain(temp)
        env["GIT_CEILING_DIRECTORIES"] = str(temp)
        subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", str(PATCH)], cwd=stage, env=env, check=True)
        differences = [name for name, digest in originals.items() if sha(stage / name) != digest]
        if differences != [BACKWARD]:
            raise RuntimeError(f"Unexpected changed source files: {differences}")
        patched_hash = sha(stage / BACKWARD)
        wheel_dir = temp / "wheel"
        wheel_dir.mkdir()
        argv = [sys.executable, "-m", "pip", "wheel", ".", "--no-build-isolation", "--no-deps", "--no-cache-dir", "--wheel-dir", str(wheel_dir)]
        log = RUNTIME / "build.log"
        print(f"Compiling without visible GPUs. Build log: {log}", flush=True)
        with log.open("wb") as output:
            subprocess.run(argv, cwd=stage, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        wheel, = wheel_dir.glob("*.whl")
        packages = RUNTIME / "packages"
        with zipfile.ZipFile(wheel) as archive:
            for name in [BINDING, EXTENSION]:
                target = packages / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
        saved_wheel = RUNTIME / wheel.name
        shutil.copyfile(wheel, saved_wheel)
        if sha(native) != EXPECTED_NATIVE or sha(packages / BINDING) != originals[BINDING]:
            raise RuntimeError("Native binary or Python wrapper integrity check failed")
        # Pin the compiled inputs individually and aggregate the unchanged GLM headers.
        glm = {name: val for name, val in originals.items() if name.startswith("third_party/glm/")}
        receipt = {
            "python": sys.version, "python_executable": sys.executable,
            "nvcc": subprocess.check_output([CUDA / "bin/nvcc.exe", "--version"], env=env, text=True).strip(),
            "msvc_tools_version": env.get("VCTOOLSVERSION"), "arch": env["TORCH_CUDA_ARCH_LIST"],
            "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
            "wheel": saved_wheel.relative_to(ROOT).as_posix(), "wheel_sha256": sha(saved_wheel),
            "extension": (packages / EXTENSION).relative_to(ROOT).as_posix(), "extension_sha256": sha(packages / EXTENSION),
            "installed_native_sha256_before_after": EXPECTED_NATIVE,
            "original_sources_sha256": {name: val for name, val in originals.items() if name not in glm},
            "glm_files": len(glm), "glm_filename_hash_manifest_sha256": hashlib.sha256(
                json.dumps(glm, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "patched_backward_cu_sha256": patched_hash, "patch_sha256": sha(PATCH),
            "changed_compilation_inputs": differences,
        }
        (HERE / "build.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(str(packages / EXTENSION), flush=True)


if __name__ == "__main__":
    main()
