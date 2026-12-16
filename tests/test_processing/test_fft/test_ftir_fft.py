# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Regression tests for FFT coordinate generation."""

import warnings

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.core.units import ur


def _ftir_chain(use_hamming=False):
    ir = scp.read_spa("irdata/interferogram/interfero.SPA")
    source_data = ir.data.copy()
    source_coord = ir.x.data.copy()

    if use_hamming:
        work = ir.dc().hamming()
        work.zf(inplace=True, size=2 * ir.size)
    else:
        work = ir.dc()
        work = work.zf(size=2 * work.size)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="divide by zero encountered.*")
        transformed = work.fft()
    return ir, work, transformed, source_data, source_coord


def _assert_ftir_coordinate(dataset):
    x = np.asarray(dataset.x.data, dtype=float)

    assert dataset.x.units == ur("cm^-1")
    assert dataset.x.title in {"wavenumber", "wavenumbers"}
    assert dataset.shape[-1] == dataset.x.size
    assert np.isfinite(x).all()
    assert np.isfinite(dataset.data).all()
    assert np.all(np.diff(x) < 0)
    assert x[0] > 4000.0
    assert abs(x[-1]) < 1.0e-12
    assert x.min() >= -1.0e-12
    assert ((x >= 400.0) & (x <= 4000.0)).sum() > 1000


def _assert_ftir_coordinate_matches_rfft_bins(source, transformed):
    x = np.asarray(transformed.x.data, dtype=float)
    spacing = abs(source.x.spacing)
    expected = np.fft.rfftfreq(source.size)[: transformed.x.size][::-1] / spacing
    expected_values = expected.to("cm^-1").magnitude
    expected = scp.Coord(expected.to("cm^-1")).data

    assert transformed.x.linear
    np.testing.assert_allclose(x, expected_values, rtol=0.0, atol=0.001)
    assert np.array_equal(x, expected)
    assert x[0] == expected[0]
    assert np.isclose(x[0], 7898.719, rtol=0.0, atol=0.001)
    assert np.isclose(x[0] - x[1], expected[0] - expected[1])
    assert np.isclose(x[0] - x[1], 1.899)


def _compare_to_omnic(dataset):
    omnic = scp.read_spa("irdata/interferogram/spectre.SPA")
    x = np.asarray(dataset.x.data, dtype=float)
    y = np.asarray(dataset.data[0], dtype=float)
    xo = np.asarray(omnic.x.data, dtype=float)
    yo = np.asarray(omnic.data[0], dtype=float)

    lo = max(x.min(), xo.min(), 400.0)
    hi = min(x.max(), xo.max(), 4000.0)
    assert lo < hi

    grid = np.linspace(lo, hi, 2000)
    yi = np.interp(grid, x[np.argsort(x)], y[np.argsort(x)])
    yoi = np.interp(grid, xo[np.argsort(xo)], yo[np.argsort(xo)])
    offset = np.median(yi - yoi)
    residual = yi - offset - yoi
    correlation = np.corrcoef(yi - yi.mean(), yoi - yoi.mean())[0, 1]

    calc_band = grid[np.argmax(yi)]
    omnic_band = grid[np.argmax(yoi)]

    assert correlation > 0.999
    assert np.sqrt(np.mean(residual**2)) < 0.03
    assert abs(calc_band - omnic_band) < 10.0


def test_ftir_interferogram_fft_coordinate_matches_spectrum_window():
    ir, work, transformed, source_data, source_coord = _ftir_chain()

    assert ir.shape == (1, 4160)
    assert work.shape == (1, 8320)
    assert transformed.shape == (1, 4160)
    _assert_ftir_coordinate(transformed)
    _assert_ftir_coordinate_matches_rfft_bins(work, transformed)
    _compare_to_omnic(transformed)
    assert np.array_equal(ir.data, source_data)
    assert np.array_equal(ir.x.data, source_coord)
    assert work.history_entries[-1]["operation"] == "zf_size"
    assert "Applied zf_size zero filling" in work.history_entries[-1]["message"]
    assert transformed.history_entries[-1]["operation"] is None
    assert transformed.history_entries[-1]["message"].startswith(
        "Applied FFT on dimension"
    )


def test_ftir_interferogram_hamming_fft_coordinate_matches_spectrum_window():
    ir, work, transformed, source_data, source_coord = _ftir_chain(use_hamming=True)

    assert ir.shape == (1, 4160)
    assert work.shape == (1, 8320)
    assert transformed.shape == (1, 4160)
    _assert_ftir_coordinate(transformed)
    _assert_ftir_coordinate_matches_rfft_bins(work, transformed)
    _compare_to_omnic(transformed)
    assert np.array_equal(ir.data, source_data)
    assert np.array_equal(ir.x.data, source_coord)
    messages = [entry["message"] for entry in work.history_entries]
    assert any("Applied general_hamming apodization" in message for message in messages)
    assert "Applied zf_size zero filling" in messages[-1]
    assert transformed.history_entries[-1]["message"].startswith(
        "Applied FFT on dimension"
    )


@pytest.mark.parametrize("units", ["ps", "ns"])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("zero_fill", [False, True])
def test_ftir_time_axis_keeps_dc_without_division_warning(units, direction, zero_fill):
    data = [[0.1, 0.5, 1.5, 5.0, 2.0, 0.7, 0.2, 0.1]]
    time = scp.Coord.arange(8) * (direction * 0.5 * ur(units))
    source = scp.NDDataset(
        data,
        coordset=[scp.Coord([0.0]), time],
        meta={"interferogram": True, "td": [1, 8]},
    )
    before = source.copy()
    work = source.zf(size=16) if zero_fill else source
    size = work.shape[-1]
    dt_seconds = abs(work.x.spacing.to("s").magnitude)
    expected_bins = np.fft.rfftfreq(size)[: size // 2][::-1]
    expected_axis = expected_bins / (dt_seconds * 299792458.0 * 100.0)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="divide by zero encountered.*")
        transformed = work.fft()

    assert transformed.x.units == ur("cm^-1")
    assert transformed.x.data[-1] == 0.0
    np.testing.assert_allclose(transformed.x.data, expected_axis, atol=0.001)
    assert np.isfinite(transformed.data).all()
    if zero_fill:
        np.testing.assert_array_equal(transformed.data, source.fft(size=size).data)
    else:
        np.testing.assert_allclose(
            transformed.data,
            [[0.6185169325199483, 0.9282050893933123, 1.7157848354955576, 2.65]],
            rtol=1.0e-14,
        )
    np.testing.assert_array_equal(source.data, before.data)
    np.testing.assert_array_equal(source.x.data, before.x.data)
    assert source.history_entries == before.history_entries


def test_generic_complex_fft_coordinate_matches_shifted_frequency_order():
    size = 1024
    spacing = 0.001
    bin_index = 64
    frequency = bin_index / (size * spacing)
    time = np.arange(size) * spacing
    data = np.exp(2j * np.pi * frequency * time)
    dataset = scp.NDDataset(
        data,
        coordset=[scp.Coord(time, units="s")],
        meta={"td": [size], "isfreq": [False]},
    )
    dataset.history = "source history"
    source_history = dataset.history_entries

    transformed = dataset.fft()
    x = np.asarray(transformed.x.data, dtype=float)
    peak_frequency = x[np.argmax(np.abs(transformed.data))]

    assert transformed.x.units == ur.Hz
    assert transformed.shape[-1] == transformed.x.size
    assert np.isclose(x[0], -1.0 / (2.0 * spacing))
    assert np.isclose(x[-1], 1.0 / (2.0 * spacing) - 1.0 / (size * spacing))
    assert np.all(np.diff(x) > 0)
    assert abs(peak_frequency - frequency) < 1.0 / (size * spacing)
    assert dataset.history_entries == source_history
    assert transformed.history_entries[0] == source_history[0]
    assert any(
        entry["operation"] is None
        and entry["message"].startswith("Applied FFT on dimension")
        for entry in transformed.history_entries
    )


def test_generic_real_fft_coordinate_matches_shifted_frequency_order():
    size = 1024
    spacing = 0.001
    bin_index = 64
    frequency = bin_index / (size * spacing)
    time = np.arange(size) * spacing
    data = np.cos(2 * np.pi * frequency * time)
    dataset = scp.NDDataset(
        data,
        coordset=[scp.Coord(time, units="s")],
        meta={"td": [size], "isfreq": [False]},
    )

    transformed = dataset.fft()
    x = np.asarray(transformed.x.data, dtype=float)
    peak_frequencies = x[np.argsort(np.abs(transformed.data))[-2:]]

    assert transformed.x.units == ur.Hz
    assert transformed.shape[-1] == transformed.x.size
    assert np.all(np.diff(x) > 0)
    assert np.allclose(np.sort(peak_frequencies), [-frequency, frequency])


def test_unrounded_laser_calibration_preserves_uniform_grid():
    coord = scp.Coord.linspace(0, 127, 128, rounding=False)
    coord.set_laser_frequency()
    assert coord.linear
    assert np.ndim(coord.spacing.magnitude) == 0
    coord._use_time_axis = True
    assert coord.linear
    assert np.ndim(coord.spacing.magnitude) == 0
    source = scp.NDDataset(np.ones(128), coordset=[coord])
    source.meta.td = [128]
    assert source.zf_size(size=256).size == 256
