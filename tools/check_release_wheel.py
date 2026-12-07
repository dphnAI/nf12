#!/usr/bin/env python3
"""Check release wheel payloads, or smoke-load an installed wheel without JIT."""

from __future__ import annotations

import argparse
import ctypes
from email.parser import BytesParser
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import tempfile
import zipfile

_SRC_SUFFIXES = {".cu", ".cpp", ".cuh", ".h", ".map", ".hip", ".metal", ".mm"}
_MACHO_DEP_CMDS = {"LC_LOAD_DYLIB", "LC_LOAD_WEAK_DYLIB", "LC_REEXPORT_DYLIB",
                   "LC_LAZY_LOAD_DYLIB", "LC_LOAD_UPWARD_DYLIB"}


def _load_toml(path: Path) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(path.read_text())
    import tomli
    return tomli.loads(path.read_text())


def _check_sources(root: Path, names: set[str]) -> None:
    assert "nf12/_jit.py" in names and "nf12/_src/CMakeLists.txt" in names
    for source in (root / "cmake").rglob("*"):
        if source.is_file():
            assert f"nf12/_src/{source.relative_to(root).as_posix()}" in names, source
    for directory in ("csrc", "include"):
        for source in (root / directory).rglob("*"):
            if source.is_file() and (source.suffix in _SRC_SUFFIXES or source.name == "CMakeLists.txt"):
                assert f"nf12/_src/{source.relative_to(root).as_posix()}" in names, source


def _macho_links(path: Path) -> tuple[list[str], list[str]]:
    out = subprocess.check_output(["otool", "-l", str(path)], text=True)
    deps, rpaths, cmd = [], [], None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("cmd "):
            cmd = s.split()[1]
        elif cmd in _MACHO_DEP_CMDS and s.startswith("name "):
            deps.append(s[5:].rsplit(" (offset ", 1)[0])
            cmd = None
        elif cmd == "LC_RPATH" and s.startswith("path "):
            rpaths.append(s[5:].rsplit(" (offset ", 1)[0])
            cmd = None
    return deps, rpaths


def _check_macho(path: Path, member: str, names: set[str], lib_dirs: dict[str, Path], required: str) -> None:
    def locate(target: str) -> str | None:
        if target in names:
            return "nf12"
        for prefix, directory in lib_dirs.items():
            if target.startswith(prefix + "/") and (directory / target[len(prefix) + 1:]).is_file():
                return prefix
        return None

    deps, rpaths = _macho_links(path)
    # Only @loader_path rpaths work after the wheel is installed on another host.
    reloc = ["nf12" if r == "@loader_path" else posixpath.normpath("nf12/" + r[len("@loader_path/"):])
             for r in rpaths if r == "@loader_path" or r.startswith("@loader_path/")]
    found_prefixes: set[str] = set()
    for dep in deps:
        if dep.startswith(("/System/Library/", "/usr/lib/")):
            continue
        if dep.startswith("@loader_path/"):
            hit = locate(posixpath.normpath("nf12/" + dep[len("@loader_path/"):]))
            assert hit is not None, f"{member}: unresolved dependency {dep}"
            found_prefixes.add(hit)
        elif dep.startswith("@rpath/"):
            rel = dep[len("@rpath/"):]
            hit = next((p for b in reloc if (p := locate(posixpath.normpath(f"{b}/{rel}")))), None)
            assert hit is not None, f"{member}: unresolved dependency {dep} (rpaths={rpaths})"
            found_prefixes.add(hit)
        else:
            raise AssertionError(f"{member}: non-portable dependency {dep}")
    assert required in found_prefixes, f"{member}: no dependency resolved against {required} (deps={deps})"
    print(f"{Path(member).name}: {len(deps)} dylib deps, @loader_path rpaths {', '.join(reloc)}")


def _check_macos_wheel(archive: zipfile.ZipFile, names: set[str], tags: frozenset, temporary: str) -> None:
    import mlx.core
    import torch

    assert tags and all(re.fullmatch(r"cp3\d+", t.interpreter) and t.abi.startswith(t.interpreter) for t in tags), tags
    for required in ("nf12/nf12.metallib", "nf12/libnf12_mps.dylib", "nf12/libnf12_mps.torch_version"):
        assert required in names, f"missing {required}"
    assert archive.read("nf12/libnf12_mps.torch_version").decode().strip(), "nf12/libnf12_mps.torch_version is empty"
    mlx_exts = sorted(n for n in names if re.fullmatch(r"nf12/_mlx_ext\.[^/]+\.so", n))
    assert len(mlx_exts) == 1, f"expected one nf12/_mlx_ext*.so, found {mlx_exts}"
    mlx_ext = mlx_exts[0]
    assert any(f".cpython-{t.abi[2:]}-" in mlx_ext for t in tags), f"{mlx_ext} does not match wheel tags {tags}"

    lib_dirs = {
        "torch/lib": Path(torch.__file__).resolve().parent / "lib",
        "mlx/lib": Path(mlx.core.__file__).resolve().parent / "lib",
    }
    for label, directory in lib_dirs.items():
        assert directory.is_dir(), f"installed {label} not found at {directory}"
    for member, prefix in (("nf12/libnf12_mps.dylib", "torch/lib"), (mlx_ext, "mlx/lib")):
        _check_macho(Path(archive.extract(member, temporary)), member, names, lib_dirs, prefix)


def check_wheel(wheel: Path, arches: str | None, platform: str) -> None:
    from packaging.specifiers import SpecifierSet
    from packaging.utils import parse_wheel_filename

    root = Path(__file__).resolve().parents[1]
    project = _load_toml(root / "pyproject.toml")["project"]
    name, version, _, tags = parse_wheel_filename(wheel.name)
    assert name == "nf12" and str(version) == project["version"], wheel.name
    assert platform in {tag.platform for tag in tags}, tags
    assert wheel.stat().st_size < 100 * 1024 * 1024, "Wheel exceeds PyPI's default size limit"
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as temporary:
        names = set(archive.namelist())
        metadata_name, = (name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        python = SpecifierSet(metadata["Requires-Python"])
        assert "3.9" not in python and all(v in python for v in ("3.10", "3.14", "3.15"))
        _check_sources(root, names)
        if platform.startswith("macosx_"):
            _check_macos_wheel(archive, names, tags, temporary)
        else:
            assert arches, "--arches is required for non-macOS wheels"
            assert all(tag.interpreter == "py3" and tag.abi == "none" for tag in tags), tags
            assert "nf12/licenses/NVIDIA_CUDA_RUNTIME.txt" in names
            expected = {f"{arch}a" if arch in {"90", "100", "103", "110", "120", "121"} else arch
                        for arch in arches.split(";")}
            for library in ("libnf12.so", "libnf12_torch.so"):
                path = Path(archive.extract(f"nf12/{library}", temporary))
                elf = subprocess.check_output(["cuobjdump", "--list-elf", str(path)], text=True)
                found = set(re.findall(r"\.sm_(\d+a?)\.", elf))
                assert expected <= found, f"{library}: missing SASS targets {expected - found}"
                ptx = subprocess.check_output(["cuobjdump", "--list-ptx", str(path)], text=True)
                assert f".sm_{max(map(int, arches.split(';')))}." in ptx, f"{library}: missing forward PTX"
                symbols = subprocess.check_output(["nm", "-D", "--undefined-only", str(path)], text=True)
                assert not any(line.split()[-1].startswith(("Py", "_Py")) for line in symbols.splitlines()), \
                    f"{library}: depends on the Python C API"
                print(f"{library}: SASS {', '.join(sorted(found, key=lambda arch: int(arch.rstrip('a'))))}; PTX present")
    print(f"Checked {wheel.name} ({wheel.stat().st_size / 1024**2:.1f} MiB)")


def smoke_load() -> None:
    import torch
    import nf12

    nf12.load()
    assert "nf12._jit" not in sys.modules, "Installed wheel tried to JIT compile"
    x = torch.empty((2, 64), dtype=torch.bfloat16, device="meta")
    packed = torch.empty((16, 96), dtype=torch.uint8, device="meta")
    escapes = torch.empty((0, 8), dtype=torch.int16, device="meta")
    y = torch.ops.nf12.linear(x, packed, escapes, 0)
    assert y.shape == (2, 16) and y.dtype == torch.bfloat16

    if sys.platform == "darwin":
        import mlx.core as mx
        import nf12.mlx

        mps_gpu = torch.backends.mps.is_available()
        if mps_gpu:
            w = torch.arange(16 * 64, dtype=torch.bfloat16, device="mps").reshape(16, 64)
            assert torch.equal(nf12.decode(nf12.encode(w)).view(torch.int16), w.view(torch.int16))
        nf12.mlx._load()
        assert "nf12._jit" not in sys.modules, "Installed wheel tried to JIT compile MLX extension"
        mlx_gpu = mx.metal.is_available()
        if mlx_gpu:
            mw = mx.arange(16 * 64, dtype=mx.bfloat16).reshape(16, 64)
            mdec = nf12.mlx.decode(nf12.mlx.encode(mw))
            mx.eval(mdec)
            assert bool(mx.array_equal(mdec.view(mx.uint16), mw.view(mx.uint16)).item())
        print(f"Loaded Metal MPS and MLX extensions: Python {sys.version.split()[0]}, "
              f"Torch {torch.__version__} (mps_gpu={mps_gpu}), MLX {mx.__version__} (mlx_gpu={mlx_gpu})")
        return

    from nf12._library import library_path

    native = ctypes.CDLL(str(library_path()))
    native.nf12_packed_bytes.argtypes = [ctypes.c_int64, ctypes.c_int64]
    native.nf12_packed_bytes.restype = ctypes.c_size_t
    assert native.nf12_packed_bytes(16, 64) == 1536
    print(f"Loaded native C API and Torch ops: Python {sys.version.split()[0]}, Torch {torch.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, nargs="?")
    parser.add_argument("--arches")
    parser.add_argument("--platform")
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    if args.load:
        smoke_load()
    elif args.wheel and args.platform:
        if args.platform.startswith("macosx_"):
            if args.arches:
                parser.error("--arches is only used for non-macOS wheels")
            check_wheel(args.wheel, None, args.platform)
        elif args.arches:
            check_wheel(args.wheel, args.arches, args.platform)
        else:
            parser.error("supply --arches TARGETS for non-macOS wheels")
    else:
        parser.error("supply WHEEL --platform TAG [--arches TARGETS], or --load")
