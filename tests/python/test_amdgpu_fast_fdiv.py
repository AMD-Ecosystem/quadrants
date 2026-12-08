"""Tests for `amdgpu_fast_fdiv`. On AMDGPU, float divides may then use the approximate reciprocal path (a few ulp
from the correctly rounded quotient), except where the quotient reaches a discrete decision. See quadrants#749 for the
failure that the exception avoids: an exactly divisible `a / b` that comes out one ulp below the integer, so that
`floor(a / b)` is off by one.

Every kernel reads the divisor from a field so that it is a runtime value and the divide is not turned into a
multiplication by a constant reciprocal.
"""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

N = 1 << 14


def _exact_quotient_inputs(seed=0):
    # a = m * b is exactly representable (|a| < 2**24), so the quotient m is an integer that a correctly rounded divide
    # returns exactly.
    rng = np.random.default_rng(seed)
    b = rng.integers(1, 200, N).astype(np.float32)
    m = rng.integers(-3000, 3000, N).astype(np.int32)
    a = (m.astype(np.float64) * b).astype(np.float32)
    return a, b, m


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_floor_of_quotient_is_exact():
    a, b, m = _exact_quotient_inputs()
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    out = qd.field(qd.i32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            out[i] = qd.floor(x[i] / y[i], qd.i32)

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    np.testing.assert_array_equal(out.to_numpy(), m)


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_int_cast_of_quotient_is_exact():
    a, b, m = _exact_quotient_inputs(1)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    out = qd.field(qd.i32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            out[i] = qd.cast(x[i] / y[i], qd.i32)

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    np.testing.assert_array_equal(out.to_numpy(), m)


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_cast_of_quotient_through_a_local_variable_and_arithmetic_is_exact():
    a, b, m = _exact_quotient_inputs(2)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    out = qd.field(qd.i32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            q = x[i] / y[i]
            t = q + 0.0
            out[i] = qd.cast(t * 1.0 - 0.0, qd.i32)

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    np.testing.assert_array_equal(out.to_numpy(), m)


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_floordiv_and_mod_of_floats_are_exact():
    a, b, m = _exact_quotient_inputs(3)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    q = qd.field(qd.f32, shape=N)
    r = qd.field(qd.f32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            q[i] = x[i] // y[i]
            r[i] = x[i] % y[i]

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    np.testing.assert_array_equal(q.to_numpy(), m.astype(np.float32))
    np.testing.assert_array_equal(r.to_numpy(), np.zeros(N, dtype=np.float32))


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_quotient_equal_to_nonzero_is_exact():
    a, b, m = _exact_quotient_inputs(4)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    expected = qd.field(qd.f32, shape=N)
    out = qd.field(qd.i32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            out[i] = 1 if x[i] / y[i] == expected[i] else 0

    x.from_numpy(a)
    y.from_numpy(b)
    expected.from_numpy(m.astype(np.float32))
    func()
    np.testing.assert_array_equal(out.to_numpy(), np.ones(N, dtype=np.int32))


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_stored_quotient_may_differ_by_a_few_ulp():
    # The contract of the setting: a quotient that is only stored is within a few ulp of the correctly rounded one.
    # That it does differ for some inputs shows that the approximate path is in use, i.e. that the exact cases above
    # are not exact simply because every divide is.
    rng = np.random.default_rng(5)
    a = rng.uniform(-1000.0, 1000.0, N).astype(np.float32)
    b = rng.uniform(0.1, 100.0, N).astype(np.float32)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    q = qd.field(qd.f32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            q[i] = x[i] / y[i]

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    got = q.to_numpy()
    ref = (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32)
    assert np.all(np.abs(got - ref) <= 3 * np.spacing(np.abs(ref)))
    assert np.any(got != ref)


@pytest.mark.parametrize("k", [-40, -3, 0, 5, 40])
@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_power_of_two_divisor_is_exact(k):
    rng = np.random.default_rng(6)
    a = (rng.standard_normal(N) * 10.0 ** rng.integers(-4, 5, N)).astype(np.float32)
    b = np.full(N, 2.0**k, dtype=np.float32)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    q = qd.field(qd.f32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            q[i] = x[i] / y[i]

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    np.testing.assert_array_equal(q.to_numpy(), (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32))


@test_utils.test(arch=qd.amdgpu, amdgpu_fast_fdiv=True)
def test_zero_numerator_gives_zero():
    rng = np.random.default_rng(7)
    b = rng.uniform(0.1, 100.0, N).astype(np.float32)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    q = qd.field(qd.f32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            q[i] = x[i] / y[i]

    x.from_numpy(np.zeros(N, dtype=np.float32))
    y.from_numpy(b)
    func()
    np.testing.assert_array_equal(q.to_numpy(), np.zeros(N, dtype=np.float32))


@test_utils.test(arch=qd.amdgpu)
def test_default_keeps_divides_correctly_rounded():
    rng = np.random.default_rng(8)
    a = rng.uniform(-1000.0, 1000.0, N).astype(np.float32)
    b = rng.uniform(0.1, 100.0, N).astype(np.float32)
    x = qd.field(qd.f32, shape=N)
    y = qd.field(qd.f32, shape=N)
    q = qd.field(qd.f32, shape=N)

    @qd.kernel
    def func():
        for i in range(N):
            q[i] = x[i] / y[i]

    x.from_numpy(a)
    y.from_numpy(b)
    func()
    ref = (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(q.to_numpy(), ref)
