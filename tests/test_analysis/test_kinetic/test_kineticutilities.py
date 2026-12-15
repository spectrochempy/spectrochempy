# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

"""
Tests for the kinetic utilities module.

Uses deterministic synthetic kinetic data throughout.
No plotting, no debug print calls, no network dependencies.
"""

import numpy as np
import pytest

from spectrochempy.analysis.kinetic import kineticutilities as ku
from spectrochempy.core.dataset.coord import Coord


# ---------------------------------------------------------------------------
# Cantera plugin availability
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    ku._cantera_is_not_available(),
    reason="requires the experimental spectrochempy-cantera plugin with Cantera",
)
def test_cu():
    """Cantera plugin should be available if not skipped."""
    assert not ku._cantera_is_not_available()


# ---------------------------------------------------------------------------
# Reaction equation regex parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "test_str, left_expected, right_expected",
    [
        ("A ->E", {"A": 1}, {"E": 1}),
        ("A +b   -> 43 C + 2 D", {"A": 1, "b": 1}, {"C": 43, "D": 2}),
        ("A+V+H->X+Y", {"A": 1, "V": 1, "H": 1}, {"X": 1, "Y": 1}),
        ("A->2E+F", {"A": 1}, {"E": 2, "F": 1}),
        ("A   +  s->2E+4F", {"A": 1, "s": 1}, {"E": 2, "F": 4}),
        ("A+3V->X+Y", {"A": 1, "V": 3}, {"X": 1, "Y": 1}),
        ("2+V->X+5Y", {"V": 1}, {"X": 1, "Y": 5}),
        ("AT+CF->SCP+2X", {"AT": 1, "CF": 1}, {"SCP": 1, "X": 2}),
        ("4 NH3 + 7 O2 → 4 NO2 + 6 H2O", {"NH3": 4, "O2": 7}, {"NO2": 4, "H2O": 6}),
    ],
)
def test_equations_regex(test_str, left_expected, right_expected):
    """Reaction equation parsing should correctly separate reactants and products."""
    species = list(left_expected.keys()) + list(right_expected.keys())
    left, right = ku._interpret_equation(test_str, species)
    assert left_expected == left
    assert right_expected == right


# ---------------------------------------------------------------------------
# Kinetic model construction
# ---------------------------------------------------------------------------


def _reactions():
    return ("A -> B", "B -> C")


def _species_concentrations():
    return {"A": 1.0, "B": 0.0, "C": 0.0}


def _k_exp():
    return np.array(((1.0e8, 52.0e3), (1.0e8, 50.0e3)))


def _k_guess():
    return np.array(((1.5e8, 52.0e3), (1.0e8, 55.0e3)))


# ---------------------------------------------------------------------------
# Fitting tests
# ---------------------------------------------------------------------------


class TestActionMassKinetics:
    """ActionMassKinetics model fitting."""

    def test_initialization(self):
        """Model construction should set expected attributes."""
        kin = ku.ActionMassKinetics(
            _reactions(), _species_concentrations(), _k_exp(), T=298.0
        )
        assert kin.n_reactions == 2
        assert kin.n_species == 3
        assert kin.species == ["A", "B", "C"]
        assert kin.A.shape == (2, 3)
        assert kin.B.shape == (2, 3)

    def test_integrate_isothermal(self):
        """Isothermal integration should return finite NDdata."""
        kin = ku.ActionMassKinetics(
            _reactions(), _species_concentrations(), _k_exp(), T=298.0
        )
        time = np.arange(0, 10)
        C = kin.integrate(time)
        assert C.shape == (10, 3)
        assert np.all(np.isfinite(C.data))
        assert C.history_entries[-1]["operation"] is None
        assert C.history_entries[-1]["message"] == "Integrated action-mass kinetics"

    def test_fit_isothermal(self):
        """Isothermal fitting should recover true Arrhenius parameters."""
        reactions = _reactions()
        species_concentrations = _species_concentrations()
        k_exp = _k_exp()
        time = np.arange(0, 10)

        kin_exp = ku.ActionMassKinetics(
            reactions, species_concentrations, k_exp, T=298.0
        )
        C_exp = kin_exp.integrate(time)

        k_guess = _k_guess()
        kin_guess = ku.ActionMassKinetics(reactions, species_concentrations, k_guess)
        res = kin_guess.fit_to_concentrations(
            C_exp,
            iexp=[0, 1, 2],
            i2iexp=[0, 1, 2],
            dict_param_to_optimize={
                "k[0].A": 1.1e8,
                "k[1].Ea": 49.0e3,
            },
            optimizer_kwargs={"xtol": 0.01, "ftol": 0.1},
        )

        assert isinstance(res, tuple) and len(res) == 3
        assert res[2].success
        assert max(res[2]["x"] - [1.0e8, 50.0e3]) < 1e-3

        C_opt = kin_guess.integrate(time)
        assert C_opt.shape == (10, 3)
        assert np.all(np.isfinite(C_opt.data))

    def test_fit_non_isothermal_single(self):
        """Non-isothermal fitting (single condition) should recover parameters."""
        reactions = _reactions()
        species_concentrations = _species_concentrations()
        k_exp = _k_exp()
        time = np.arange(0, 10)

        def T(t):
            T = np.zeros_like(t)
            for i, ti in enumerate(t):
                if ti < 2.5:
                    T[i] = 298.0
                elif ti < 7.5:
                    T[i] = 298.0 + (308.0 - 298.0) * ti
                else:
                    T[i] = 308.0
            return T

        kin = ku.ActionMassKinetics(reactions, species_concentrations, k_exp, T=T)
        C_exp = kin.integrate(time, k_dt=0.01)
        assert C_exp.shape == (10, 3)
        assert np.all(np.isfinite(C_exp.data))

        k_guess = _k_guess()
        kin_guess = ku.ActionMassKinetics(
            reactions, species_concentrations, k_guess, T=T
        )
        res = kin_guess.fit_to_concentrations(
            C_exp,
            iexp=[0, 1, 2],
            i2iexp=[0, 1, 2],
            dict_param_to_optimize={
                "k[0].A": 1.1e8,
                "k[1].Ea": 49.0e3,
            },
            optimizer_kwargs={"xtol": 0.01, "ftol": 0.1},
            ivp_solver_kwargs={"k_dt": 0.1},
        )

        assert isinstance(res, tuple) and len(res) == 3
        assert res[2].success
        assert max((res[2]["x"] - [1.0e8, 50.0e3]) / [1.0e8, 50.0e3]) < 0.05

        C_opt = kin_guess.integrate(time, k_dt=0.1)
        assert C_opt.shape == (10, 3)
        assert np.all(np.isfinite(C_opt.data))

    def test_fit_non_isothermal_multi(self):
        """Non-isothermal fitting (multiple conditions) should recover parameters."""
        reactions = _reactions()
        k_exp = _k_exp()
        time = (np.arange(0, 10), np.arange(0, 10, 0.5))

        def T(t):
            T = np.zeros_like(t)
            for i, ti in enumerate(t):
                if ti < 2.5:
                    T[i] = 298.0
                elif ti < 7.5:
                    T[i] = 298.0 + (308.0 - 298.0) * ti
                else:
                    T[i] = 308.0
            return T

        def T2(t):
            T = np.zeros_like(t)
            for i, ti in enumerate(t):
                if ti < 2.5:
                    T[i] = 298.0
                elif ti < 7.5:
                    T[i] = 298.0 + (320.0 - 298.0) * ti
                else:
                    T[i] = 320.0
            return T

        species_concentrations = (
            {"A": 1.0, "B": 0.0, "C": 0.0},
            {"A": 1.0, "B": 0.2, "C": 0.0},
        )

        kin = ku.ActionMassKinetics(reactions, species_concentrations, k_exp, T=(T, T2))
        C_exp = kin.integrate(time, k_dt=0.01)
        assert isinstance(C_exp, list) and len(C_exp) == 2
        for c in C_exp:
            assert np.all(np.isfinite(c.data))
        assert C_exp[0].shape[1] == 3
        assert C_exp[1].shape[1] == 3

        k_guess = _k_guess()
        kin_guess = ku.ActionMassKinetics(
            reactions, species_concentrations, k_guess, T=(T, T2)
        )
        res = kin_guess.fit_to_concentrations(
            C_exp,
            iexp=[0, 1, 2],
            i2iexp=[0, 1, 2],
            dict_param_to_optimize={
                "k[0].A": 1.1e8,
                "k[1].Ea": 49.0e3,
            },
            optimizer_kwargs={"xtol": 0.01, "ftol": 0.1},
            ivp_solver_kwargs={"k_dt": 0.1},
        )

        assert isinstance(res, tuple) and len(res) == 3
        assert res[2].success
        assert max((res[2]["x"] - [1.0e8, 50.0e3]) / [1.0e8, 50.0e3]) < 0.05

        C_opt = kin_guess.integrate(time, k_dt=0.1)
        assert isinstance(C_opt, list) and len(C_opt) == 2
        for c in C_opt:
            assert np.all(np.isfinite(c.data))


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("units", [None, "dimensionless", "s", "min"])
def test_integrate_time_coord_preserves_values_and_metadata(units):
    """Use coordinate magnitudes unchanged and copy their time metadata."""
    time = Coord(
        [0.0, 0.1, 0.7, 2.0],
        units=units,
        title="elapsed time",
        labels=["start", "first", "second", "end"],
    )
    time.meta["experiment"] = "UV"
    original_name = time.name
    original = time.copy()
    kin = ku.ActionMassKinetics(_reactions(), _species_concentrations(), [0.5, 0.05])
    expected = kin.integrate(time.data, rtol=1e-8, atol=1e-10)
    result = kin.integrate(time, rtol=1e-8, atol=1e-10)

    np.testing.assert_array_equal(result.data, expected.data)
    np.testing.assert_allclose(result.data[:, 0], np.exp(-0.5 * time.data), rtol=1e-6)
    np.testing.assert_array_equal(result.y.data, original.data)
    np.testing.assert_array_equal(result.y.labels, original.labels)
    assert result.y.title == original.title
    assert result.y.units == original.units
    assert result.y.meta == original.meta
    assert expected.y.units is None
    assert expected.y.title == "time"

    result.y.title = "changed"
    result.y.meta["experiment"] = "another run"
    assert time.title == original.title
    assert time.name == original_name
    assert time.meta == original.meta
    np.testing.assert_array_equal(time.data, original.data)
    np.testing.assert_array_equal(time.labels, original.labels)


@pytest.mark.parametrize("k_dt", [None, 0.1])
def test_integrate_time_coord_non_isothermal(k_dt):
    """Both temperature integration paths use the coordinate's numeric scale."""
    time = Coord([0.0, 0.5, 1.0, 2.0], units="min")
    kin = ku.ActionMassKinetics(
        _reactions(), _species_concentrations(), _k_exp(), T=lambda t: 298.0 + t
    )
    expected = kin.integrate(time.data, k_dt=k_dt)
    result = kin.integrate(time, k_dt=k_dt)
    np.testing.assert_array_equal(result.data, expected.data)
    np.testing.assert_array_equal(result.y.data, time.data)
    assert result.y.units == time.units


def test_integrate_mixed_time_grids():
    """Each experimental condition keeps its own coordinate or array contract."""
    times = (
        Coord([0.0, 0.5, 1.0], units="min", title="first run"),
        np.array([0.0, 1.0, 2.0, 3.0]),
        Coord([0.0, 2.0, 5.0], units="s", title="third run"),
    )
    kin = ku.ActionMassKinetics(
        _reactions(),
        tuple(_species_concentrations() for _ in times),
        [0.5, 0.05],
        T=(298.0, 298.0, 298.0),
    )
    expected = kin.integrate([t.data if isinstance(t, Coord) else t for t in times])
    result = kin.integrate(times)
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual.data, reference.data)
    for i in (0, 2):
        np.testing.assert_array_equal(result[i].y.data, times[i].data)
        assert result[i].y.units == times[i].units
        assert result[i].y.title == times[i].title
    assert result[1].y.units is None
    assert result[1].y.title == "time"


@pytest.mark.parametrize("return_meta", [False, True])
def test_integrate_time_coord_array_return(return_meta):
    """Raw array and solver-metadata return modes also accept coordinates."""
    time = Coord([0.0, 0.5, 2.0], units="min")
    kin = ku.ActionMassKinetics(_reactions(), _species_concentrations(), [0.5, 0.05])
    kwargs = {"return_NDDataset": False, "return_meta": return_meta}
    expected = kin.integrate(time.data, **kwargs)
    result = kin.integrate(time, **kwargs)
    if return_meta:
        np.testing.assert_array_equal(result[0], expected[0])
        np.testing.assert_array_equal(result[1].t, time.data)
    else:
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("units", ["nm", "K"])
def test_integrate_rejects_non_time_coordinate_units(units):
    kin = ku.ActionMassKinetics(_reactions(), _species_concentrations(), [0.5, 0.05])
    with pytest.raises(ValueError, match="time units or be unitless"):
        kin.integrate(Coord([0.0, 1.0, 2.0], units=units))


@pytest.mark.parametrize("time", [Coord(), Coord(labels=["start", "end"])])
def test_integrate_rejects_coordinates_without_numeric_values(time):
    kin = ku.ActionMassKinetics(_reactions(), _species_concentrations(), [0.5, 0.05])
    with pytest.raises(ValueError, match="numeric values"):
        kin.integrate(time)


def test_jacobian_with_stoichiometric_coefficient_above_one():
    """The analytical jacobian should match finite differences of the rates."""
    kin = ku.ActionMassKinetics(
        ["B -> C", "A -> 2B", "2C -> D"],
        {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0},
        [5.0, 0.1, 0.7],
    )
    k = kin._arrhenius
    C0 = np.array([0.6, 0.3, 0.2, 0.1])

    def rates(C):
        return np.array(
            eval(kin._write_production_rates(), {"k": k, "C": C}), dtype=float
        )

    jac = np.array(eval(kin._write_jacobian(), {"k": k, "C": C0}), dtype=float)
    eps = 1e-7
    numerical = np.empty_like(jac)
    for j in range(len(C0)):
        dC = np.zeros_like(C0)
        dC[j] = eps
        numerical[:, j] = (rates(C0 + dC) - rates(C0 - dC)) / (2 * eps)
    np.testing.assert_allclose(jac, numerical, rtol=1e-6, atol=1e-9)


def test_fit_uses_lowercase_method(monkeypatch):
    """`method` in optimizer_kwargs should select the optimizer."""
    used = []
    real_minimize = ku.minimize

    def spy(*args, **kwargs):
        used.append(kwargs["method"])
        return real_minimize(*args, **kwargs)

    monkeypatch.setattr(ku, "minimize", spy)
    time = np.arange(0, 10)
    C_exp = ku.ActionMassKinetics(
        _reactions(), _species_concentrations(), [1.0, 0.3]
    ).integrate(time)
    kin = ku.ActionMassKinetics(_reactions(), _species_concentrations(), [0.5, 0.5])
    kin.fit_to_concentrations(
        C_exp,
        [0, 1, 2],
        [0, 1, 2],
        {"k[0]": 0.5, "k[1]": 0.5},
        optimizer_kwargs={"method": "L-BFGS-B", "options": {"disp": False}},
    )
    kin.fit_to_concentrations(
        C_exp,
        [0, 1, 2],
        [0, 1, 2],
        {"k[0]": 0.5, "k[1]": 0.5},
        optimizer_kwargs={"Method": "Powell", "options": {"disp": False}},
    )
    assert used == ["L-BFGS-B", "Powell"]


@pytest.mark.parametrize("options", [{"maxiter": 10}, {"disp": False, "maxiter": 10}])
def test_fit_partial_optimizer_options(monkeypatch, options):
    original = options.copy()
    real_minimize = ku.minimize

    def check_options(*args, **kwargs):
        assert kwargs["options"] == {"disp": True, **original}
        return real_minimize(*args, **kwargs)

    monkeypatch.setattr(ku, "minimize", check_options)
    kin = ku.ActionMassKinetics(["A -> B"], {"A": 1.0, "B": 0.0}, [0.5])
    concentrations = kin.integrate([0.0, 1.0, 2.0, 3.0])
    _, _, result = kin.fit_to_concentrations(
        concentrations,
        [0, 1],
        [0, 1],
        {"k[0]": 0.5},
        optimizer_kwargs={"options": options},
    )
    assert result.success
    assert options == original


def test_fit_left_op_ties_parameters_and_sets_optimum():
    """left_op should tie parameters and the model should hold the optimum."""
    reactions = ["A -> B", "B -> C", "C -> D"]
    conc = {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}
    time = np.linspace(0, 10, 41)
    C_exp = ku.ActionMassKinetics(reactions, conc, [1.0, 0.3, 0.3]).integrate(time)
    kin = ku.ActionMassKinetics(reactions, conc, [0.5, 0.1, 0.9])
    left_op = np.array([[1.0, 0, 0], [0, 1, 0], [0, 1, 0]])  # k[2] := k[1]
    Ckin, _, res = kin.fit_to_concentrations(
        C_exp,
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        {"k[0]": 0.5, "k[1]": 0.1},
        optimizer_kwargs={"left_op": left_op, "options": {"disp": False}},
    )
    np.testing.assert_allclose(res.x, [1.0, 0.3], rtol=1e-3)
    np.testing.assert_allclose(kin._arrhenius, [res.x[0], res.x[1], res.x[1]])
    np.testing.assert_allclose(np.sum((C_exp.data - Ckin) ** 2), res.fun)


def test_fit_non_idempotent_left_op_is_not_applied_cumulatively():
    """left_op should be applied once per evaluation, not accumulated."""
    reactions = ["A -> B", "B -> C"]
    conc = {"A": 1.0, "B": 0.0, "C": 0.0}
    time = np.linspace(0, 10, 21)
    C_exp = ku.ActionMassKinetics(reactions, conc, [1.0, 0.6]).integrate(time)
    kin = ku.ActionMassKinetics(reactions, conc, [0.5, 0.2])
    left_op = np.array([[1.0, 0.0], [0.5, 0.5]])  # k[1] := 0.5 k[0] + 0.1
    _, _, res = kin.fit_to_concentrations(
        C_exp,
        [0, 1, 2],
        [0, 1, 2],
        {"k[0]": 0.5},
        optimizer_kwargs={
            "left_op": left_op,
            "method": "Powell",
            "options": {"disp": False},
        },
    )
    np.testing.assert_allclose(res.x, [1.0], rtol=1e-3)
    np.testing.assert_allclose(kin._arrhenius, [res.x[0], 0.5 * res.x[0] + 0.1])


def test_callable_temperature_without_k_dt():
    """k(T(t)) should be evaluated at each step when k_dt is not given."""
    arrhenius = [[1.0e8, 52.0e3], [1.0e8, 50.0e3]]
    time = np.linspace(0, 10, 21)

    def T(t):
        return 298.0 + 2.0 * t

    kin = ku.ActionMassKinetics(_reactions(), _species_concentrations(), arrhenius, T=T)
    C = kin.integrate(time, rtol=1e-8, atol=1e-10)
    C_jac = kin.integrate(time, rtol=1e-8, atol=1e-10, use_jac=True, method="BDF")
    C_grid = kin.integrate(time, k_dt=1e-3, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(C.data, C_jac.data, atol=1e-6)
    np.testing.assert_allclose(C.data, C_grid.data, atol=1e-3)
    np.testing.assert_allclose(C.data.sum(axis=1), 1.0, atol=1e-6)


def test_callable_temperature_requires_arrhenius_parameters():
    """Plain rate constants cannot be combined with T(t)."""
    kin = ku.ActionMassKinetics(
        _reactions(), _species_concentrations(), [1.0, 0.3], T=lambda t: 300.0 + t
    )
    with pytest.raises(ValueError, match="requires Arrhenius parameters"):
        kin.integrate(np.arange(0, 5))
