# SPDX-License-Identifier: Apache-2.0
"""Release wheel checker tests (no GPU or CUDA toolkit required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import types
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("check_release_wheel", ROOT / "tools" / "check_release_wheel.py")
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)


def _base_entries(version: str) -> dict[str, bytes]:
    entries = {
        f"nf12-{version}.dist-info/METADATA": (
            f"Metadata-Version: 2.3\nName: nf12\nVersion: {version}\nRequires-Python: >=3.10\n"
        ).encode(),
        "nf12/_jit.py": b"",
        "nf12/_src/CMakeLists.txt": b"",
    }
    for source in (ROOT / "cmake").rglob("*"):
        if source.is_file():
            entries[f"nf12/_src/{source.relative_to(ROOT).as_posix()}"] = b""
    for directory in ("csrc", "include"):
        for source in (ROOT / directory).rglob("*"):
            if source.is_file() and (source.suffix in checker._SRC_SUFFIXES or source.name == "CMakeLists.txt"):
                entries[f"nf12/_src/{source.relative_to(ROOT).as_posix()}"] = b""
    return entries


def _write_wheel(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def _compile_macho(tmp_path: Path, name: str, link_flags: list[str], *, bundle: bool = False) -> bytes:
    src = tmp_path / "stub.c"
    if not src.exists():
        src.write_text("int nf12_stub(void) { return 0; }\n")
    out = tmp_path / name
    kind = ["-bundle", "-undefined", "dynamic_lookup"] if bundle else ["-dynamiclib"]
    subprocess.run(["clang", *kind, str(src), "-o", str(out), *link_flags], check=True)
    return out.read_bytes()


def test_linux_wheel_and_source_completeness(monkeypatch, tmp_path):
    version = checker._load_toml(ROOT / "pyproject.toml")["project"]["version"]
    entries = {
        **_base_entries(version),
        "nf12/licenses/NVIDIA_CUDA_RUNTIME.txt": b"license",
        "nf12/libnf12.so": b"elf",
        "nf12/libnf12_torch.so": b"elf",
    }
    wheel = _write_wheel(tmp_path / f"nf12-{version}-py3-none-manylinux_2_28_x86_64.whl", entries)

    def fake_output(cmd, text=True):
        if cmd[:2] == ["cuobjdump", "--list-elf"]:
            return "ELF file 1: a.sm_80.cubin\nELF file 2: b.sm_90a.cubin\n"
        if cmd[:2] == ["cuobjdump", "--list-ptx"]:
            return "PTX file 1: a.sm_90.ptx\n"
        if cmd[0] == "nm":
            return "                 U cudaMalloc\n"
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(checker.subprocess, "check_output", fake_output)
    checker.check_wheel(wheel, "80;90", "manylinux_2_28_x86_64")

    for missing in (
        "nf12/_src/cmake/Metal.cmake",
        "nf12/_src/csrc/hip/CMakeLists.txt",
        "nf12/_src/csrc/metal/codec.metal",
        "nf12/_src/csrc/metal/ops_mps.mm",
    ):
        _write_wheel(wheel, {k: v for k, v in entries.items() if k != missing})
        with pytest.raises(AssertionError):
            checker.check_wheel(wheel, "80;90", "manylinux_2_28_x86_64")


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("clang"), reason="macOS clang/otool test")
def test_macos_wheel_macho_links_and_failures(tmp_path):
    import torch
    mx = pytest.importorskip("mlx.core")

    version = checker._load_toml(ROOT / "pyproject.toml")["project"]["version"]
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    mlx_lib = Path(mx.__file__).resolve().parent / "lib"

    mps = _compile_macho(tmp_path, "libnf12_mps.dylib", [
        f"-L{torch_lib}", "-ltorch", "-ltorch_cpu", "-lc10", "-framework", "Metal",
        "-Wl,-rpath,@loader_path/../torch/lib", f"-Wl,-rpath,{torch_lib}",
    ])
    mlx_ext = _compile_macho(tmp_path, "_mlx_ext.cpython-312-darwin.so", [
        f"-L{mlx_lib}", "-lmlx", "-framework", "Metal",
        "-Wl,-rpath,@loader_path/../mlx/lib", f"-Wl,-rpath,{mlx_lib}",
    ], bundle=True)
    entries = {
        **_base_entries(version),
        "nf12/nf12.metallib": b"MTLB",
        "nf12/libnf12_mps.dylib": mps,
        "nf12/libnf12_mps.torch_version": f"{torch.__version__}\n".encode(),
        "nf12/_mlx_ext.cpython-312-darwin.so": mlx_ext,
    }
    wheel = tmp_path / f"nf12-{version}-cp312-cp312-macosx_14_0_arm64.whl"
    checker.check_wheel(_write_wheel(wheel, entries), None, "macosx_14_0_arm64")

    with pytest.raises(AssertionError, match="nf12.metallib"):
        checker.check_wheel(_write_wheel(wheel, {k: v for k, v in entries.items() if k != "nf12/nf12.metallib"}),
                            None, "macosx_14_0_arm64")

    py3_wheel = _write_wheel(tmp_path / f"nf12-{version}-py3-none-macosx_14_0_arm64.whl", entries)
    with pytest.raises(AssertionError):
        checker.check_wheel(py3_wheel, None, "macosx_14_0_arm64")

    abs_rpath = _compile_macho(tmp_path, "libnf12_mps_abs.dylib",
                               [f"-L{torch_lib}", "-ltorch", f"-Wl,-rpath,{torch_lib}"])
    with pytest.raises(AssertionError, match="unresolved dependency"):
        checker.check_wheel(_write_wheel(wheel, {**entries, "nf12/libnf12_mps.dylib": abs_rpath}),
                            None, "macosx_14_0_arm64")

    ext_lib = tmp_path / "liblocal.dylib"
    subprocess.run(["clang", "-dynamiclib", str(tmp_path / "stub.c"),
                    "-install_name", str(ext_lib), "-o", str(ext_lib)], check=True)
    non_portable = _compile_macho(tmp_path, "libnf12_mps_np.dylib",
                                  [f"-L{torch_lib}", "-ltorch", str(ext_lib), "-Wl,-rpath,@loader_path/../torch/lib"])
    with pytest.raises(AssertionError, match="non-portable dependency"):
        checker.check_wheel(_write_wheel(wheel, {**entries, "nf12/libnf12_mps.dylib": non_portable}),
                            None, "macosx_14_0_arm64")


def test_smoke_load_macos_guards_against_jit(monkeypatch, capsys):
    import torch
    import nf12
    from nf12 import reference

    real_mps = torch.backends.mps.is_available()
    try:
        import mlx.core as real_mx
    except ImportError:
        real_mx = None

    fake_mlx_core = types.SimpleNamespace(__version__="0.32.4", metal=types.SimpleNamespace(is_available=lambda: False))
    fake_nf12_mlx = types.SimpleNamespace(_load=lambda: None)
    fake_ops = types.SimpleNamespace(nf12=types.SimpleNamespace(
        linear=lambda x, packed, escapes, base: torch.empty(
            (x.shape[0], packed.shape[0]), dtype=torch.bfloat16, device="meta"
        )
    ))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(nf12, "load", lambda: None)
    monkeypatch.setattr(torch, "ops", fake_ops)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mlx_core))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)
    monkeypatch.setitem(sys.modules, "nf12.mlx", fake_nf12_mlx)
    monkeypatch.delitem(sys.modules, "nf12._jit", raising=False)
    checker.smoke_load()
    out = capsys.readouterr().out
    assert "mps_gpu=False" in out and "mlx_gpu=False" in out

    if real_mps and real_mx is not None and real_mx.metal.is_available():
        called: list[str] = []

        def fake_mps_encode(w):
            called.append("mps_encode")
            return reference.encode(w.cpu())

        def fake_mps_decode(enc):
            called.append("mps_decode")
            return reference.decode(*enc).to("mps")

        def fake_mlx_encode(w):
            called.append("mlx_encode")
            return w

        def fake_mlx_decode(w):
            called.append("mlx_decode")
            return w

        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        monkeypatch.setattr(nf12, "encode", fake_mps_encode)
        monkeypatch.setattr(nf12, "decode", fake_mps_decode)
        monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=real_mx))
        monkeypatch.setitem(sys.modules, "mlx.core", real_mx)
        monkeypatch.setattr(fake_nf12_mlx, "encode", fake_mlx_encode, raising=False)
        monkeypatch.setattr(fake_nf12_mlx, "decode", fake_mlx_decode, raising=False)
        checker.smoke_load()
        out = capsys.readouterr().out
        assert "mps_gpu=True" in out and "mlx_gpu=True" in out
        assert called == ["mps_encode", "mps_decode", "mlx_encode", "mlx_decode"]

    def trigger_jit():
        sys.modules["nf12._jit"] = types.ModuleType("nf12._jit")

    monkeypatch.setattr(fake_nf12_mlx, "_load", trigger_jit)
    with pytest.raises(AssertionError, match="JIT"):
        checker.smoke_load()
