import importlib
import json

import numpy as np
import pytest

import spectrochempy as scp


def _collection(data, grid, **kwargs):
    pressure = scp.Coord([0.004] * len(data), units="torr", title="pressure")
    return scp.NDDataset(
        data,
        coordset=[pressure, scp.Coord(grid, units="cm^-1")],
        units="V",
        **kwargs,
    )


def test_exact_profiles_keep_repeated_coordinates_and_provenance(tmp_path):
    source = _collection([[-4, -2, 0, 4], [-8, -4, 0, 8]], [4, 2, 0, -4])
    source.set_coordset(
        y=[source.y.copy(), scp.Coord(labels=["first", "second"], title="replicate")],
        x=[source.x.copy(), scp.Coord([1, 2, 3, 4], title="channel")],
    )
    source.y.select(2)
    source.x.select(2)
    source.annotate("acquired spectra")
    source.meta["processing"] = {"reference": "signal"}
    bounds = (200 * scp.ur.m**-1, 0)

    result = scp.integrate(source.T, bounds, axis=0, noise_std=100 * scp.ur.mV)
    assert isinstance(result, scp.IntegrationResult)
    assert result.valid.tolist() == [True, True]
    assert result.reason.tolist() == [None, None]
    assert result.uncertainty_status.tolist() == ["available", "available"]
    np.testing.assert_array_equal(result.value.data, [-2, -4])
    np.testing.assert_allclose(result.uncertainty.data, np.sqrt(2) * 0.1)
    assert result.value.units == scp.ur.V / scp.ur.cm
    assert result.value.dims == result.uncertainty.dims == ["y"]
    assert result.uncertainty.coordset == result.value.coordset
    assert result.value.y.default_index == source.y.default_index
    np.testing.assert_array_equal(result.value.y._2.data, [0.004, 0.004])
    np.testing.assert_array_equal(result.value.y._1.labels, ["first", "second"])
    assert result.value.y._2.units == scp.ur.torr
    assert result.value.meta["processing"] == {"reference": "signal"}

    history = result.history_entries
    entry = history[-1]
    assert history[0] == source.history_entries[0]
    assert entry["operation"] == "integrate"
    assert entry["parameters"]["retained_dims"] == ["y"]
    assert entry["parameters"]["bounds"]["x"]["effective"] == [0, 2]
    assert entry["parameters"]["bounds"]["x"]["requested"][0]["value"] == 200
    assert entry["parameters"]["contributing_samples_per_integral"] == 2
    json.dumps(entry["parameters"], allow_nan=False)
    entry["parameters"]["retained_dims"].clear()
    assert result.history_entries[-1]["parameters"]["retained_dims"] == ["y"]
    assert len(source.history_entries) == 1
    assert "IntegrationResult (2/2 valid)" in repr(result)
    assert "IntegrationResult (2/2 valid)" in result._repr_html_()
    assert "standard uncertainty of area" in result._repr_html_()

    saved = result.value.save_as(tmp_path / "area.scp", confirm=False)
    restored = scp.NDDataset.load(saved)
    assert restored.history_entries == result.history_entries
    assert restored.coordset == result.value.coordset
    np.testing.assert_array_equal(restored.data, result.value.data)
    result.value.y._2[0] = 4
    np.testing.assert_array_equal(source.y._2.data, [0.004, 0.004])
    np.testing.assert_array_equal(result.uncertainty.y._2.data, [0.004, 0.004])


@pytest.mark.parametrize("transpose", [False, True])
def test_tensor_profile_matches_full_region_results(transpose):
    source = scp.NDDataset(
        np.array([1.0, -4])[:, None, None]
        * (1 + np.array([4.0, 1, 0]))[None, :, None]
        * (2 + np.array([0.0, 1, 3])),
        coordset=[
            scp.Coord(labels=["first", "second"]),
            scp.Coord([4, 1, 0], units="s"),
            scp.Coord([0, 1, 3], units="m"),
        ],
        units="V",
    )
    bounds = {"y": (0.5, 3), "x": (0.5, 2)}
    result = (source.T if transpose else source).integrate(bounds, noise_std=1)

    assert result.value.dims == ["z"]
    assert result.value.units == scp.ur.V * scp.ur.s * scp.ur.m
    np.testing.assert_array_equal(result.value.z.labels, ["first", "second"])
    np.testing.assert_allclose(result.value.data, [33.515625, -134.0625])
    for index in range(source.shape[0]):
        plane = source[index].squeeze()
        scalar = plane.integrate_region(bounds, noise_std=1)
        np.testing.assert_equal(result.value.data[index], scalar.value)
        np.testing.assert_equal(result.uncertainty.data[index], scalar.uncertainty)
        scalar_dataset = plane.integrate(bounds, noise_std=1)
        assert scalar_dataset.value.shape == scalar_dataset.valid.shape == ()
        assert scalar_dataset.value.dims == []
        assert scalar_dataset.value.data.item() == scalar.value
        assert scalar_dataset.uncertainty.data.item() == scalar.uncertainty


def test_local_invalid_support_and_background_are_independent():
    data = [
        [0, 1, 2, 9, 8, 2, 4, 6],
        [0, 1, 2, 9, 8, 1, np.nan, np.inf],
        [1e300, 1, 2, 9, 8, 2, 4, 6],
        [np.inf, 1, 2, 9, 8, 2, 4, 6],
        [np.nan, 1, 2, 9, 8, 2, 4, 6],
    ]
    mask = np.zeros_like(data, dtype=bool)
    mask[[0, 0, 2], [3, 5, 0]] = True
    source = _collection(data, np.arange(8), mask=mask)
    result = source.integrate((0.5, 1.5), dim=-1, noise_bounds=(5, 7))

    np.testing.assert_array_equal(result.value.data, [1, 1, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(result.value.mask, [False, False, True, True, True])
    assert result.reason.tolist() == [None, None, *(["incomplete_support"] * 3)]
    assert result.uncertainty_status.tolist() == [
        "available",
        "insufficient_background",
        *(["incomplete_support"] * 3),
    ]
    np.testing.assert_allclose(
        result.uncertainty.data,
        [np.sqrt(2) * np.linalg.norm([0.125, 0.75, 0.125]), *([np.nan] * 4)],
    )
    np.testing.assert_array_equal(
        result.uncertainty.mask, [False, True, True, True, True]
    )
    np.testing.assert_array_equal(source.data, data)
    with pytest.raises(ValueError, match="overlaps"):
        source.integrate((0.5, 1.5), dim="x", noise_bounds=(1.6, 4))


def test_active_native_grid_is_used_and_only_selected_axes_are_validated():
    grid = np.array([0, 1, 3], dtype=np.float64) + [0, 1e-8, 0]
    source = _collection([[0, 1, 3], [0, 2, 6]], [2, 2, 2])
    source.x = [source.x.copy(), scp.Coord(grid, units="m", title="displacement")]
    source.x.select(2)
    result = source.integrate(dim="x")

    expected = (grid[1] - grid[0]) * 0.5 + (grid[2] - grid[1]) * 2
    np.testing.assert_array_equal(result.value.data, [expected, 2 * expected])
    np.testing.assert_array_equal(result.value.y.data, [0.004, 0.004])
    assert result.value.units == scp.ur.V * scp.ur.m
    assert result.uncertainty is None
    assert result.uncertainty_status.tolist() == ["not_requested"] * 2
    with pytest.raises(ValueError, match="monotone"):
        source.integrate(dim="y")


def test_retained_reference_to_integrated_axis_keeps_coordinates():
    source = scp.NDDataset(np.ones((3, 3)))
    source.set_coordset(x=scp.Coord([1, 2, 3], units="m"), y="x")
    result = source.integrate(axis="x")
    assert result.value.dims == ["y"]
    np.testing.assert_array_equal(result.value.y.data, [1, 2, 3])
    assert result.value.y.units == scp.ur.m


def test_large_integer_grid_and_uncertainty_numeric_range():
    start = 2**62
    grid = scp.Coord(np.array([start, start + 1, start + 5], dtype=np.int64))
    source = scp.NDDataset([1, 2, 3], coordset=[grid])
    assert source.integrate({"x": (start + 1, start)}).value.data.item() == 1.5

    wide = scp.NDDataset([1e-310, 2e-310], coordset=[scp.Coord([0, 1e300])])
    result = wide.integrate(dim="x", noise_std=1e200)
    assert result.valid.item()
    assert result.value.data.item() == pytest.approx(1.5e-10)
    assert result.uncertainty_status.item() == "numeric_range"
    assert result.uncertainty.mask
    assert np.isnan(result.uncertainty.data.item())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "bounds mapping or select a dimension"),
        ({"bounds": {}}, "one or more dataset dimensions"),
        ({"bounds": {"w": (0, 1)}}, "one or more dataset dimensions"),
        ({"bounds": {"x": (0, 1)}, "dim": "x"}, "bounds keys or dim/axis"),
        ({"dim": "x", "axis": -1}, "only one of dim and axis"),
        ({"axis": -3}, "out of range"),
        ({"dim": "w"}, "Unknown integration dimension"),
        ({"bounds": {"x": (0, 4)}}, "inside the grid"),
        ({"bounds": {"x": (1, 1)}}, "inside the grid"),
        ({"bounds": {"x": (False, 1)}}, "finite real scalar"),
        ({"bounds": {"x": (0, 1 * scp.ur.s)}}, "Invalid bounds"),
        ({"dim": "x", "method": "simpson"}, "exact edges is undefined"),
        ({"dim": "x", "edges": "nearest"}, "supports method"),
        ({"dim": "x", "noise_std": -1}, "nonnegative"),
        ({"dim": "x", "noise_std": 0, "noise_bounds": (0, 1)}, "at most one"),
    ],
)
def test_invalid_requests_are_rejected(kwargs, message):
    source = _collection([[0, 1, 3], [0, 2, 6]], [0, 1, 3])
    with pytest.raises(ValueError, match=message):
        source.integrate(**kwargs)


def test_discovery_preserves_quadrature_module():
    package = importlib.import_module("spectrochempy.analysis.integration")
    module = importlib.import_module("spectrochempy.analysis.integration.integrate")
    assert package.integrate is module
    assert {"integrate", "IntegrationResult"} <= set(dir(scp))
    assert scp.trapezoid is module.trapezoid
    assert scp.simpson is module.simpson
    assert scp.integrate is package.exact.integrate
    np.testing.assert_equal(
        _collection([[1, 1], [2, 2]], [0, 1]).integrate(dim="x").value.data,
        [1, 2],
    )
