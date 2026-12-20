# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

"""Core IRIS tests — moved from core to plugin."""

import sys
import warnings
from os import environ
from unittest.mock import Mock

import logging

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.utils import docutils as chd

from spectrochempy_iris import IRIS
from spectrochempy_iris import IrisKernel
from spectrochempy_iris._core import _Smat
from spectrochempy_iris._core import _solve_osqp_lambda


@pytest.mark.parametrize("kind", ["product-first-order", "reactant-first-order"])
def test_kinetic_kernel_preserves_historical_time_labels(kind):
    data = scp.NDDataset([[2, 3], [3, 5], [4, 5]])
    unnamed = scp.Coord([1, 2, 3], units="min")
    named = scp.Coord([1, 2, 3], units="min", title="time", name="y")
    a = IrisKernel(data, kind, p=unnamed, q=[-3.0, -2.0, 3]).kernel
    b = IrisKernel(data, kind, p=named, q=[-3.0, -2.0, 3]).kernel
    np.testing.assert_allclose(a.data, b.data)
    assert a.y.units == scp.ur.s
    assert b.y.units == scp.ur.min
    assert unnamed.units == scp.ur.min


def test_kinetic_kernel_rejects_incompatible_default_coordinate_units():
    data = scp.NDDataset([[2, 3], [3, 5], [4, 5]])
    with pytest.raises(TypeError):
        IrisKernel(
            data,
            "reactant-first-order",
            p=scp.Coord([1, 2, 3], units="m"),
            q=[-3, -2, 3],
        ).kernel


def test_kinetic_kernel_same_units_skips_conversion(monkeypatch):
    from spectrochempy.core.dataset.basearrays import ndarray

    def reject_context(obj):
        raise AssertionError("context should not be consulted")

    monkeypatch.setattr(ndarray, "_setup_applicable_unit_context", reject_context)
    data = scp.NDDataset([[2, 3], [3, 5], [4, 5]])
    kernel = IrisKernel(
        data, "reactant-first-order", p=scp.Coord([1, 2, 3], units="s"), q=[-3, -2, 3]
    ).kernel
    assert kernel.y.units == scp.ur.s


@pytest.fixture
def osqp():
    module = pytest.importorskip("osqp")
    if not hasattr(module, "default_algebra"):
        pytest.skip("requires modern OSQP")
    return module


def test_regularized_iris_runs_without_optional_qp_solvers(monkeypatch):
    for solver in ("osqp", "quadprog"):
        monkeypatch.setitem(sys.modules, solver, None)

    observations = scp.Coord(np.arange(5))
    grid = scp.Coord(np.arange(4))
    channels = scp.Coord(np.arange(2))
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])
    spectra = scp.NDDataset(np.ones((5, 2)), coordset=[observations, channels])
    regularization = [-4, -2, 3]

    iris = IRIS(reg_par=regularization, workers=2, log_level="INFO").fit(
        spectra, kernel
    )
    assert iris.qpsolver == "nnls"
    assert iris.f.shape == (3, 4, 2)
    assert "The nnls fit runs in a single process." in iris.log
    for solver in ("osqp", "quadprog"):
        with pytest.raises(ImportError, match=f"qpsolver='{solver}'"):
            IRIS(qpsolver=solver, reg_par=regularization).fit(spectra, kernel)


def test_iris_parallel_fixed_grid_matches_sequential_fit(monkeypatch, osqp):
    monkeypatch.setattr(osqp, "default_algebra", lambda: "builtin")
    observations = scp.Coord(np.arange(5))
    channels = scp.Coord(np.arange(6))
    grid = scp.Coord(np.arange(4))
    spectra = scp.NDDataset(
        np.arange(30.0).reshape(5, 6), coordset=[observations, channels]
    )
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])
    with warnings.catch_warnings(record=True) as serial_warnings:
        warnings.simplefilter("always", PendingDeprecationWarning)
        serial = IRIS(qpsolver="osqp", reg_par=[-4, -2, 3], workers=1).fit(
            spectra, kernel
        )
    with warnings.catch_warnings(record=True) as parallel_warnings:
        warnings.simplefilter("always", PendingDeprecationWarning)
        parallel = IRIS(
            qpsolver="osqp", reg_par=[-4, -2, 3], workers=2, log_level="INFO"
        ).fit(spectra, kernel)
    assert "Starting OSQP workers for a 4-point kernel grid" in parallel.log
    serial_messages = [
        str(item.message)
        for item in serial_warnings
        if item.category is PendingDeprecationWarning
    ]
    assert [
        str(item.message)
        for item in parallel_warnings
        if item.category is PendingDeprecationWarning
    ] == serial_messages
    if serial_messages:
        with (
            warnings.catch_warnings(),
            pytest.raises(PendingDeprecationWarning),
        ):
            warnings.simplefilter("error", PendingDeprecationWarning)
            IRIS(qpsolver="osqp", reg_par=[-4, -2, 3], workers=2).fit(spectra, kernel)

    for actual, reference in (
        (parallel.f, serial.f),
        (parallel.lambdas, serial.lambdas),
        (parallel.RSS, serial.RSS),
        (parallel.SM, serial.SM),
    ):
        actual = np.asarray(actual.data)
        reference = np.asarray(reference.data)
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        assert actual.tobytes() == reference.tobytes()


@pytest.mark.parametrize(
    ("points", "reg_par", "warning_is_error"),
    [
        (np.arange(4.0), [-4, 3, 3], False),
        (np.arange(4) * 1e-100, [9, 10, 3], True),
    ],
    ids=["negative-penalty", "overflowing-penalty"],
)
def test_iris_workers_keep_invalid_grid_failures_sequential(
    monkeypatch, capfd, points, reg_par, warning_is_error, osqp
):
    monkeypatch.setattr(osqp, "default_algebra", lambda: "builtin")
    if not warning_is_error:
        monkeypatch.setitem(IRIS._fit.__globals__, "_Smat", lambda q: -_Smat(q))
    observations = scp.Coord(np.arange(5))
    channels = scp.Coord(np.arange(6))
    grid = scp.Coord(points, rounding=False)
    spectra = scp.NDDataset(
        np.arange(30.0).reshape(5, 6), coordset=[observations, channels]
    )
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])
    native_output = []

    for workers in (1, 2):
        with np.errstate(over="warn", invalid="warn"), warnings.catch_warnings():
            if warning_is_error:
                warnings.filterwarnings(
                    "error", "overflow encountered in multiply", RuntimeWarning
                )
            error = RuntimeWarning if warning_is_error else osqp.OSQPException
            with pytest.raises(error):
                IRIS(qpsolver="osqp", reg_par=reg_par, workers=workers).fit(
                    spectra, kernel
                )
        native_output.append(capfd.readouterr())

    assert native_output[0] == native_output[1]


@pytest.mark.parametrize("workers", [1, 2])
def test_iris_reports_penalty_underflow_for_each_channel(monkeypatch, workers, osqp):
    monkeypatch.setattr(osqp, "default_algebra", lambda: "builtin")
    observations = scp.Coord(np.arange(5))
    channels = scp.Coord(np.arange(6))
    grid = scp.Coord(np.arange(4) * 1e100, rounding=False)
    spectra = scp.NDDataset(
        np.arange(30.0).reshape(5, 6), coordset=[observations, channels]
    )
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])

    with np.errstate(under="warn"), warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always", RuntimeWarning)
        IRIS(qpsolver="osqp", reg_par=[-25, -24, 2], workers=workers).fit(
            spectra, kernel
        )

    underflow_warnings = sum(
        str(item.message) == "underflow encountered in multiply" for item in emitted
    )
    assert underflow_warnings == 12

    with np.errstate(under="warn"), warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            "underflow encountered in multiply",
            RuntimeWarning,
            module=r"^spectrochempy_iris\._core$",
        )
        with pytest.raises(RuntimeWarning, match="underflow encountered in multiply"):
            IRIS(qpsolver="osqp", reg_par=[-25, -24, 2], workers=workers).fit(
                spectra, kernel
            )


def test_osqp_lambda_reports_penalty_overflow_for_each_channel():
    grid = np.arange(4) * (1.55e306 ** (-1 / 3))
    problem = (
        np.eye(4),
        np.ones((6, 4)),
        np.eye(4),
        np.zeros(4),
        np.full(4, np.inf),
        _Smat(grid),
    )
    solver = Mock()
    solver.solve.return_value.x = np.ones(4)
    with (
        np.errstate(over="warn"),
        pytest.warns(
            RuntimeWarning, match="overflow encountered in multiply"
        ) as emitted,
    ):
        _solve_osqp_lambda(10.0, problem, lambda: solver)

    assert solver.solve.call_count == len(emitted) == 6


@pytest.mark.parametrize(
    ("points", "expected_sm"),
    [
        (np.arange(4, dtype=np.longdouble), 24.0),
        (np.arange(4) * (1 + 0.1j), 24.0 / abs(1 + 0.1j) ** 3),
        (np.array([0.0, 1.0, 2.0, 0.0]), np.nan),
        (np.arange(3.0, -1.0, -1.0), 24.0),
    ],
    ids=["longdouble", "complex", "coincident-endpoints", "descending"],
)
def test_iris_wide_dataset_sharpness_for_unusual_grids(points, expected_sm):
    observations = scp.Coord(np.arange(5))
    channels = scp.Coord(np.arange(6))
    try:
        grid = scp.Coord(points, dtype=points.dtype)
    except TypeError as exc:
        # Newer core versions reject complex grid points during construction.
        if not np.iscomplexobj(points) or "Coordinates must be real" not in str(exc):
            raise
        return
    spectra = scp.NDDataset(np.ones((5, 6)), coordset=[observations, channels])
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])

    with np.errstate(divide="ignore", invalid="ignore"):
        model = IRIS(reg_par=None).fit(spectra, kernel)

    np.testing.assert_array_equal(model.f.data, np.ones((1, 4, 6)))
    np.testing.assert_allclose(model.SM.data, [expected_sm])


@pytest.mark.parametrize(
    ("grid_step", "amplitude"),
    [(5.8e107, 1e160), (5e-103, 10.0), (1.0, 1e-81)],
    ids=["subnormal-penalty", "overflowing-sharpness", "underflowing-sharpness"],
)
def test_iris_wide_dataset_sharpness_at_extreme_scales(grid_step, amplitude):
    observations = scp.Coord(np.arange(5))
    channels = scp.Coord(np.arange(6))
    grid = scp.Coord(np.arange(4) * grid_step, rounding=False)
    data = np.zeros((5, 6))
    data[:4] = amplitude
    spectra = scp.NDDataset(data, coordset=[observations, channels])
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])

    with np.errstate(over="ignore", invalid="ignore"):
        model = IRIS(reg_par=None).fit(spectra, kernel)
        distribution = model.f.data[0]
        expected_sm = np.linalg.norm(distribution.T @ _Smat(grid.data) @ distribution)
    np.testing.assert_allclose(model.SM.data, [expected_sm], rtol=1e-12, atol=0)


def test_iris_kernel_and_penalty_are_invariant_to_grid_reversal():
    spectra = scp.NDDataset(
        np.ones((5, 2)),
        coordset=[scp.Coord(np.linspace(0.1, 1, 5)), scp.Coord(np.arange(2))],
    )
    ascending = IrisKernel(spectra, "langmuir", q=[-4, 0, 5]).kernel
    descending = IrisKernel(spectra, "langmuir", q=[0, -4, 5]).kernel

    np.testing.assert_array_equal(descending.x.data[::-1], ascending.x.data)
    np.testing.assert_array_equal(descending.data[:, ::-1], ascending.data)
    penalty = _Smat(descending.x.data)
    np.testing.assert_array_equal(penalty[::-1, ::-1], _Smat(ascending.x.data))
    assert np.all(np.linalg.eigvalsh(penalty) > 0)


def test_regularized_nnls_satisfies_optimality_on_both_grid_orders():
    pressure = np.linspace(0.1, 1, 5)
    spectra = scp.NDDataset(
        np.column_stack((pressure, -pressure)),
        coordset=[scp.Coord(pressure), scp.Coord(np.arange(2))],
    )
    ascending = IrisKernel(spectra, "langmuir", q=[-4, 0, 5]).kernel
    descending = IrisKernel(spectra, "langmuir", q=[0, -4, 5]).kernel
    options = {"qpsolver": "nnls", "reg_par": [-3, -1, 3]}
    forward = IRIS(**options).fit(spectra, ascending)
    reverse = IRIS(**options).fit(spectra, descending)
    np.testing.assert_allclose(forward.f.data, reverse.f.data[:, ::-1], atol=1e-12)

    kernel = ascending.data
    penalty = _Smat(ascending.x.data)
    for strength, coefficients in zip(
        forward.lambdas.data, forward.f.data, strict=True
    ):
        gradient = kernel.T @ (kernel @ coefficients - spectra.data)
        gradient += strength * (penalty @ coefficients)
        assert np.all(coefficients >= 0)
        assert np.all(gradient >= -1e-12)
        np.testing.assert_allclose(gradient[coefficients > 0], 0, atol=1e-12)


@pytest.fixture
def adaptive_iris_inputs():
    pressure = np.linspace(0.1, 1, 5)
    spectra = scp.NDDataset(
        np.column_stack((pressure, -pressure)),
        coordset=[scp.Coord(pressure), scp.Coord(np.arange(2))],
    )
    kernel = IrisKernel(spectra, "langmuir", q=[-4, 0, 5])
    return spectra, kernel


def test_adaptive_nnls_preserves_search_bounds_on_refit(adaptive_iris_inputs):
    spectra, kernel = adaptive_iris_inputs
    iris = IRIS(qpsolver="nnls", reg_par=[-4, -2]).fit(spectra, kernel)
    strengths = iris.lambdas.data.copy()
    np.testing.assert_allclose(strengths[[0, -1]], [1e-4, 1e-2], atol=0)

    iris.fit(spectra, kernel)
    np.testing.assert_array_equal(iris.lambdas.data, strengths)


@pytest.mark.parametrize("reg_par", [[-4, -2], [-4, -2, 3]])
def test_iris_can_disable_regularization_on_refit(adaptive_iris_inputs, reg_par):
    spectra, kernel = adaptive_iris_inputs
    iris = IRIS(reg_par=reg_par).fit(spectra, kernel)
    previous = iris.result
    previous.parameters["reg_par"][0] = -10
    assert iris.result.parameters["reg_par"] == reg_par

    iris.reg_par = [-3, -1]
    iris.qpsolver = "osqp"
    iris.reg_par = None
    np.testing.assert_array_equal(iris.result.lambdas.data, previous.lambdas.data)
    np.testing.assert_array_equal(iris.result.f.data, previous.f.data)
    assert iris.result.parameters["reg_par"] == reg_par
    assert iris.result.parameters["qpsolver"] == "nnls"

    iris.fit(spectra, kernel)
    reference = IRIS(reg_par=None).fit(spectra, kernel)

    np.testing.assert_array_equal(iris.lambdas.data, [0])
    np.testing.assert_array_equal(iris.f.data, reference.f.data)
    np.testing.assert_array_equal(iris.RSS, reference.RSS)
    np.testing.assert_array_equal(iris.SM, reference.SM)
    assert iris.result.parameters["reg_par"] is None
    assert not iris.result.parameters["regularization"]
    assert not iris.result.parameters["search_reg"]


def test_adaptive_nnls_uses_positive_curvature_at_initial_points(adaptive_iris_inputs):
    spectra, kernel = adaptive_iris_inputs
    iris = IRIS(reg_par=[-10, -6], log_level="INFO").fit(spectra, kernel)

    strengths = iris.lambdas.data
    np.testing.assert_allclose(strengths[[0, -1]], [1e-10, 1e-6], atol=0)
    assert np.all(np.isfinite(iris.RSS))
    assert np.all(np.isfinite(iris.SM))
    assert "optimum found:" in iris.log


@pytest.mark.parametrize(
    ("curvatures", "selected"),
    [([1, 0, 0, 0], 1), ([np.inf, 2, 0, 0], 2), ([1, 2, 3, 4], 4)],
)
def test_adaptive_nnls_uses_valid_curvature_at_convergence(
    adaptive_iris_inputs, monkeypatch, curvatures, selected
):
    spectra, kernel = adaptive_iris_inputs
    menger = Mock(side_effect=curvatures)
    info = Mock()
    monkeypatch.setitem(IRIS._fit.__globals__, "_menger", menger)
    monkeypatch.setitem(IRIS._fit.__globals__, "info_", info)
    IRIS(reg_par=[-4, -3.94], log_level="INFO").fit(spectra, kernel)

    assert menger.call_count == 4
    optimum_messages = [
        call.args[0] for call in info.call_args_list if "optimum found" in call.args[0]
    ]
    assert len(optimum_messages) == 1
    assert optimum_messages[0].endswith(f"curvature = {selected:.3f}")


def test_adaptive_iris_stops_at_terminal_flat_bracket(
    adaptive_iris_inputs, monkeypatch
):
    spectra, kernel = adaptive_iris_inputs
    menger = Mock(return_value=0)
    monkeypatch.setitem(IRIS._fit.__globals__, "_menger", menger)

    with pytest.raises(ValueError, match="could not find positive curvature"):
        IRIS(reg_par=[-4, -3.98]).fit(spectra, kernel)

    assert menger.call_count == 2


@pytest.mark.parametrize("solver", ["nnls", "osqp"])
def test_adaptive_iris_rejects_undefined_curvature(solver):
    if solver == "osqp":
        pytest.importorskip("osqp")
    pressure = np.linspace(0.1, 1, 5)
    spectra = scp.NDDataset(
        np.zeros((pressure.size, 1)),
        coordset=[scp.Coord(pressure), scp.Coord([0])],
    )
    kernel = IrisKernel(spectra, "langmuir", q=[-4, 0, 5])
    with (
        np.errstate(divide="raise", invalid="raise"),
        pytest.raises(ValueError, match="finite, positive residuals and sharpness"),
    ):
        IRIS(qpsolver=solver, reg_par=[-4, -2]).fit(spectra, kernel)


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (np.column_stack((np.ones(5), np.full(5, -1e160))), "over"),
        (np.full((5, 2), -1e-170), "under"),
    ],
)
def test_adaptive_iris_reports_unusable_diagnostics_in_strict_numpy_mode(data, error):
    observations = scp.Coord(np.arange(5))
    grid = scp.Coord(np.arange(4))
    channels = scp.Coord(np.arange(2))
    kernel = scp.NDDataset(np.eye(5, 4), coordset=[observations, grid])
    spectra = scp.NDDataset(data, coordset=[observations, channels])

    with np.errstate(**{error: "raise"}):
        with pytest.raises(ValueError, match="Use a fixed regularization grid"):
            IRIS(reg_par=[-4, -2]).fit(spectra, kernel)
        with pytest.raises(FloatingPointError, match=f"{error}flow"):
            IRIS(reg_par=[-4, -2, 3]).fit(spectra, kernel)


def test_IRIS_docstrings():
    chd.PRIVATE_CLASSES = []  # do not test private class docstring
    module = "spectrochempy_iris._core"
    chd.check_docstrings(
        module,
        obj=IRIS,
        # exclude some errors - remove whatever you want to check
        exclude=["SA01", "EX01", "ES01", "GL11", "GL08", "PR01"],
    )


def test_analysis_iris_kernel():
    X = scp.read_omnic("irdata/CO@Mo_Al2O3.SPG")[:, 2105.0:1995.0]
    p = [
        0.00300,
        0.00400,
        0.00900,
        0.01400,
        0.02100,
        0.02600,
        0.03600,
        0.05100,
        0.09300,
        0.15000,
        0.20300,
        0.30000,
        0.40400,
        0.50300,
        0.60200,
        0.70200,
        0.80100,
        0.90500,
        1.00400,
    ]
    X.coordset.update(y=scp.Coord(p, title="pressure", units="torr"))
    # Using the `update` method is mandatory because it will preserve the name.
    # Indeed, setting using X.coordset[0] = Coord(...) fails unless name is specified: Coord(..., name='y')

    # test the docstring example
    k1 = IrisKernel(X, K="langmuir", p=np.linspace(0, 1, 19), q=np.logspace(-10, 1, 10))
    assert str(k1.kernel) == "NDDataset: [float64] unitless (shape: (y:19, x:10))"

    # without specifying p
    k2 = IrisKernel(X, "langmuir", q=np.logspace(-10, 1, 10))
    assert str(k2.kernel) == "NDDataset: [float64] unitless (shape: (y:19, x:10))"

    # using a function F
    F = lambda p, q: np.exp(-q) * p[:, None] / (1 + np.exp(-q) * p[:, None])
    k3 = IrisKernel(X, F, p=np.linspace(0, 1, 19), q=np.logspace(-10, 1, 10))
    assert np.all(k3.kernel.data == k1.kernel.data)

    # p and q can also be passed as coordinates:
    p0 = scp.Coord(np.linspace(0, 1, 19), name="pressure", title="p", units="torr")
    q0 = scp.Coord(
        np.logspace(-10, 1, 10),
        name="reduced adsorption energy",
        title=r"$\Delta_{ads}G^{0}/RT$",
        units="",
    )
    k4 = IrisKernel(X, "langmuir", p=p0, q=q0)
    assert np.all(k4.kernel.data == k1.kernel.data)
    pass


def test_IRIS():
    # Define the dataset to fit with the IRIS model
    # we change timestamp coordinates with the corresponding measured pressures.
    X = scp.read_omnic("irdata/CO@Mo_Al2O3.SPG")[:, 2105.0:1995.0]
    # X[:, 2000.0:2004.0] = scp.MASKED  # Test with a mask
    p = [
        0.00300,
        0.00400,
        0.00900,
        0.01400,
        0.02100,
        0.02600,
        0.03600,
        0.05100,
        0.09300,
        0.15000,
        0.20300,
        0.30000,
        0.40400,
        0.50300,
        0.60200,
        0.70200,
        0.80100,
        0.90500,
        1.00400,
    ]

    X.coordset.update(y=scp.Coord(p, title="pressure", units="torr"))
    # Using the `update` method is mandatory because it will preserve the name.
    # Indeed, setting using X.coordset[0] = Coord(...) fails unless name is specified: Coord(..., name='y')

    # Define a kernel
    q = [-8, -1, 10]
    K = IrisKernel(X, "langmuir", q=q)

    # Create an IRIS object with no regularization parameters
    iris1 = IRIS()

    # Fit the IRIS model with a langmuir kernel
    iris1.fit(X, K)

    f1 = iris1.f.copy()
    assert f1.shape == (1, q[2], X.shape[1])
    assert f1.history_entries[-1]["operation"] is None
    assert f1.history_entries[-1]["message"] == (
        f"Computed 2D IRIS distribution from {X.name}"
    )

    X_hat = iris1.inverse_transform()
    assert X_hat.squeeze().shape == X.shape

    # test with callable
    def ker(p, q):
        return np.exp(-q) * p[:, None] / (1 + np.exp(-q) * p[:, None])

    K = IrisKernel(X, ker, q=iris1.q)
    iris1.fit(X, K)
    f2 = iris1.f.copy()
    assert f2.shape == (1, q[2], X.shape[1])
    assert f1 == f2
    K1 = iris1.K  # keep it for later

    # no regularization, ca, 1D, p and q passed as a ndarrays
    X2 = X[:, 2110.0]
    K1D = IrisKernel(X2, "ca", p=p, q=iris1.K.x.data)
    iris1.fit(X2, K1D)
    f1d = iris1.f.copy()
    assert f1d.shape == (1, q[2], 1)

    # manual regularization, keeping the previous langmuir kernel
    reg_par = [-4, -2, 3]
    iris2 = IRIS(reg_par=reg_par)
    iris2.fit(X, K1)
    f2 = iris2.f
    assert f2.shape == (reg_par[2], q[2], X.shape[1])
    sharpness_matrix = _Smat(iris2.q.data)
    np.testing.assert_allclose(
        iris2.SM.data,
        [np.linalg.norm(fi.T @ sharpness_matrix @ fi) for fi in f2.data],
        rtol=1e-11,
    )

    iris2.plotlcurve()
    _ = iris2.f[-2].plot(method="contour")
    _ = iris2.plot_merit(-2)

    # with automated search, keeping the previous kernel
    reg_par = [-4, -2]
    iris3 = IRIS(reg_par=reg_par)
    iris3.fit(X, K1)
    f3 = iris3.f
    assert (f3.shape[1], f3.shape[2]) == (q[2], X.shape[1])
    with np.errstate(under="warn"):
        legacy_metric = IRIS(reg_par=reg_par).fit(X, K1)
    np.testing.assert_array_equal(f3.data, legacy_metric.f.data)
    np.testing.assert_array_equal(iris3.RSS.data, legacy_metric.RSS.data)
    np.testing.assert_array_equal(iris3.lambdas.data, legacy_metric.lambdas.data)
    np.testing.assert_allclose(iris3.SM.data, legacy_metric.SM.data, rtol=1e-11)

    iris_nnls = IRIS(qpsolver="nnls", reg_par=reg_par).fit(X, K1)
    assert iris_nnls.f.shape[1:] == f3.shape[1:]
    assert np.all(iris_nnls.f.data >= 0)
    assert iris_nnls.f.shape[0] > 4
    distributions = iris_nnls.f.data
    residuals = X.data - K1.data @ distributions
    penalty = _Smat(K1.x.data)
    np.testing.assert_allclose(iris_nnls.RSS, np.sum(residuals**2, axis=(1, 2)))
    np.testing.assert_allclose(
        iris_nnls.SM,
        np.linalg.norm(
            distributions.transpose(0, 2, 1) @ penalty @ distributions, axis=(1, 2)
        ),
    )

    # test other kernels (beware: it is chemical non-sense !)
    q = [5, 1, 10]
    iris4 = IRIS()
    K4 = IrisKernel(X, "diffusion", q=q)
    iris4.fit(X, K4)
    f4 = iris4.f
    assert f4.shape == (1, q[2], X.shape[1])

    q = [5, 1, 10]
    K5 = IrisKernel(X, "product-first-order", q=q)
    iris4.fit(X, K5)
    f5 = iris4.f
    assert f5.shape == (1, q[2], X.shape[1])

    q = [5, 1, 10]
    K6 = IrisKernel(X[::-1], "reactant-first-order", q=q)
    iris4.fit(X, K6)
    f6 = iris4.f
    assert f6.shape == (1, q[2], X.shape[1])

    q = [5, 1, 10]
    K7 = IrisKernel(X[::-1], "stejskal-tanner", q=q)
    iris4.fit(X, K7)
    f7 = iris4.f
    assert f7.shape == (1, q[2], X.shape[1])


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR"])
@pytest.mark.parametrize("kwargs", [{}, {"log_level": None}], ids=["omitted", "none"])
def test_constructor_preserves_global_level(level, kwargs):
    initial = scp.get_loglevel()
    try:
        scp.set_loglevel(level)
        IRIS(**kwargs)
        assert scp.get_loglevel() == getattr(logging, level)
        assert logging.getLogger("spectrochempy").level == getattr(logging, level)
    finally:
        scp.set_loglevel(initial)


@pytest.mark.parametrize(
    "level, expected", [("WARNING", logging.WARNING), (logging.INFO, logging.INFO)]
)
def test_constructor_explicit_level_changes_global(level, expected):
    initial = scp.get_loglevel()
    try:
        scp.set_loglevel("DEBUG")
        IRIS(log_level=level)
        assert scp.get_loglevel() == expected
        assert logging.getLogger("spectrochempy").level == expected
    finally:
        scp.set_loglevel(initial)
