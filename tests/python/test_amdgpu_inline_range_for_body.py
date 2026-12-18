"""Guards the inlining of the range-for task body on AMDGPU. A functional test would still pass if the body went back
out of line, just run slower, so this asserts the shape of the generated code instead: the AMDGCN of a range-for
kernel must hold no separate body function, and the task function must make no call.
"""

import glob
import re

import numpy as np

import quadrants as qd

from tests.helpers import test_utils

# Conditional stores in the kernel body, two basic blocks each. LLVM's AMDGPU target stops inlining once caller and
# callee together exceed 1100 basic blocks (amdgpu-inline-max-bb), so without the always-inline attribute a body of
# this size stays a separate function; one of 548 stores is still inlined, one of 550 is not.
STORES = 600


@test_utils.test(arch=qd.amdgpu, print_kernel_amdgcn=True, offline_cache=False)
def test_amdgpu_range_for_body_is_inlined(monkeypatch, tmp_path):
    # print_kernel_amdgcn writes .gcn dumps to the process CWD; isolate them.
    monkeypatch.chdir(tmp_path)

    n = 64

    @qd.kernel
    def mark_below(x: qd.types.ndarray(dtype=qd.f32, ndim=1), y: qd.types.ndarray(dtype=qd.i32, ndim=2)):
        for i in range(n):
            for k in qd.static(range(STORES)):
                if x[i] > k:
                    y[i, k] = k + 1

    x = np.linspace(0.0, STORES, n, dtype=np.float32)
    y = np.zeros((n, STORES), dtype=np.int32)
    mark_below(x, y)

    steps = np.arange(STORES)[None, :]
    np.testing.assert_array_equal(y, np.where(x[:, None] > steps, steps + 1, 0))

    gcn_files = sorted(glob.glob(str(tmp_path / "quadrants_kernel_amdgcn_*.gcn")))
    assert gcn_files, "expected print_kernel_amdgcn to emit a .gcn dump, but none was found"
    asm = "\n".join(open(f, encoding="utf-8", errors="replace").read() for f in gcn_files)

    # The dump holds every function of the module, one ".type <name>,@function" per function.
    starts = [(m.start(), m.group(1)) for m in re.finditer(r"^\s*\.type\s+(\S+),@function", asm, re.M)]
    ends = [start for start, _ in starts[1:]] + [len(asm)]
    functions = {name: asm[start:end] for (start, name), end in zip(starts, ends)}

    body_functions = sorted(name for name in functions if name.startswith("function_body"))
    assert not body_functions, (
        f"expected the range-for body inside the task function, but the AMDGCN defines {body_functions} as separate "
        "functions. The always-inline attribute did not reach the body."
    )
    tasks = {name: text for name, text in functions.items() if "mark_below" in name}
    assert tasks, f"expected a task function of mark_below in the AMDGCN, found {sorted(functions)}"
    for name, text in tasks.items():
        calls = text.count("s_swappc_b64")
        assert calls == 0, f"expected no call in {name}, found {calls} s_swappc_b64"
