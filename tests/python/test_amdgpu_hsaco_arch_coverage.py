"""Regression test for the committed AMDGPU yield-check HSACO bundle's architecture coverage.

`quadrants/runtime/amdgpu/checkpoint_yield_check_hsaco.h` holds a clang offload bundle with one code object per AMD
architecture, built by `scripts/build_checkpoint_yield_check_hsaco.py`. `hipModuleLoadData` picks the code object of the
current device from it and fails with HIP error 200 when the device's architecture is missing, which makes every
`qd.checkpoint(yield_on=...)` launch fail on that GPU (gfx950, MI350X / MI355X, was missing once).

This test parses the bundle table in pure Python (no ROCm toolchain, no GPU) and asserts the bundle holds exactly the
architectures of `OFFLOAD_ARCHES`, that each entry is an AMDGPU ELF code object, and that the header and the script
agree.
"""

import re
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_checkpoint_yield_check_hsaco as hsaco_script  # noqa: E402

_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
_ELF_MAGIC = b"\x7fELF"
_EM_AMDGPU = 224
_AMDGPU_TARGET_PREFIX = "hipv4-amdgcn-amd-amdhsa--"
_HOST_TARGET_PREFIX = "host-"

# Architectures the bundle must cover, hand-maintained so that dropping one from `OFFLOAD_ARCHES` is caught here.
EXPECTED_ARCHES = {
    "gfx90a",  # CDNA2, MI200
    "gfx942",  # CDNA3, MI300A / MI300X
    "gfx950",  # CDNA4, MI350X / MI355X
    "gfx1010",
    "gfx1011",
    "gfx1012",
    "gfx1030",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1200",
    "gfx1201",
}


def _read_bundle():
    text = hsaco_script.OUT_HEADER.read_text()
    body = text.split("kCheckpointYieldCheckKernelHsaco[] = {", 1)[1].split("};", 1)[0]
    data = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))
    size = int(re.search(r"kCheckpointYieldCheckKernelHsacoSize = (\d+);", text).group(1))
    return data, size


def _parse_bundle(data):
    """Return {target id: code object bytes} of a clang offload bundle (little endian, 64-bit fields)."""
    assert data[: len(_BUNDLE_MAGIC)] == _BUNDLE_MAGIC
    pos = len(_BUNDLE_MAGIC)
    (num_entries,) = struct.unpack_from("<Q", data, pos)
    pos += 8
    entries = {}
    for _ in range(num_entries):
        offset, size, id_size = struct.unpack_from("<QQQ", data, pos)
        pos += 24
        target = data[pos : pos + id_size].decode()
        pos += id_size
        entries[target] = data[offset : offset + size]
    return entries


def test_bundle_size_matches_header():
    data, size = _read_bundle()
    assert len(data) == size


def test_bundle_covers_expected_arches():
    data, _ = _read_bundle()
    targets = _parse_bundle(data)
    arches = {t[len(_AMDGPU_TARGET_PREFIX) :] for t in targets if t.startswith(_AMDGPU_TARGET_PREFIX)}
    other = [t for t in targets if not t.startswith((_AMDGPU_TARGET_PREFIX, _HOST_TARGET_PREFIX))]
    assert not other, f"unexpected bundle entries: {other}"
    assert arches == EXPECTED_ARCHES, (
        f"missing: {sorted(EXPECTED_ARCHES - arches)}, unexpected: {sorted(arches - EXPECTED_ARCHES)}. Add the arch to "
        f"OFFLOAD_ARCHES in scripts/build_checkpoint_yield_check_hsaco.py and regenerate the header."
    )


def test_bundle_code_objects_are_amdgpu_elf():
    data, _ = _read_bundle()
    for target, blob in _parse_bundle(data).items():
        if not target.startswith(_AMDGPU_TARGET_PREFIX):
            continue
        assert blob[:4] == _ELF_MAGIC, target
        (machine,) = struct.unpack_from("<H", blob, 18)
        assert machine == _EM_AMDGPU, target


def test_script_and_header_agree():
    assert set(hsaco_script.OFFLOAD_ARCHES) == EXPECTED_ARCHES
    header_text = hsaco_script.OUT_HEADER.read_text()
    # The header comment wraps its arch list, so compare with whitespace collapsed.
    flat = re.sub(r"\s*\n//\s*", " ", header_text)
    assert f"Offload arches: {', '.join(hsaco_script.OFFLOAD_ARCHES)}" in flat
