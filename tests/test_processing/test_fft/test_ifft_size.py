# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy import Coord
from spectrochempy import NDDataset
from spectrochempy import ur


def _frequency_dataset(shape=(2, 8), transformed_axis=-1):
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    data = data + 1.0j * (data[::-1] + 0.5)
    spectrum = np.fft.fftshift(
        np.fft.fft(data, axis=transformed_axis), axes=transformed_axis
    )

    coords = [Coord.arange(length) for length in shape]
    size = shape[transformed_axis]
    frequencies = np.fft.fftshift(np.fft.fftfreq(size, d=0.25))
    coords[transformed_axis] = Coord(frequencies, units="Hz", title="frequency")
    return NDDataset(spectrum, coordset=coords, title="synthetic spectrum")


def _expected_ifft(dataset, size, axis=-1):
    unshifted = np.fft.ifftshift(dataset.data, axes=axis)
    return np.fft.ifft(unshifted, n=size, axis=axis)


def _assert_time_coordinate(result, spectrum, size, dim="x"):
    frequency = spectrum.coordset[dim]
    expected_step = 1.0 / (size * abs(frequency.spacing))
    expected = np.arange(size) * expected_step.to("us").magnitude

    coordinate = result.coordset[dim]
    assert coordinate.title == "time"
    assert coordinate.units == expected_step.to("us").units
    np.testing.assert_allclose(coordinate.data, expected, rtol=2.0e-4)


def test_ifft_default_and_equal_size_preserve_existing_result_and_source():
    spectrum = _frequency_dataset()
    original_data = spectrum.data.copy()
    original_coordinate = spectrum.x.copy()

    default = spectrum.ifft()
    equal = spectrum.ifft(size=spectrum.x.size)

    assert default.shape == spectrum.shape
    np.testing.assert_allclose(default.data, _expected_ifft(spectrum, 8))
    np.testing.assert_allclose(equal.data, default.data)
    _assert_time_coordinate(default, spectrum, 8)
    _assert_time_coordinate(equal, spectrum, 8)
    np.testing.assert_array_equal(spectrum.data, original_data)
    assert spectrum.x == original_coordinate


def test_fft_ifft_roundtrip_preserves_values_coordinate_and_domain_metadata():
    data = np.arange(8, dtype=float) + 1.0j * np.arange(8, 16, dtype=float)
    time = Coord.arange(8) * 0.25
    time.units = "s"
    time.title = "time"
    source = NDDataset(data, coordset=[time])
    source.meta.td = [source.size]
    source.meta.isfreq = [False]

    spectrum = source.fft()
    result = spectrum.ifft()

    assert spectrum.meta.isfreq == [True]
    assert result.meta.isfreq == [False]
    np.testing.assert_allclose(result.data, source.data)
    np.testing.assert_allclose(result.x.to("s").data, source.x.data)


def test_fft_ifft_roundtrip_with_dense_frequency_bins():
    size = 32768
    dwell = 1 / 12019.2307692
    time = np.arange(size) * dwell
    data = np.exp(2j * np.pi * 0.125 * np.arange(size))
    source = NDDataset(
        data,
        coordset=[Coord(time, units="s", rounding=False, sigdigits=15)],
        meta={"td": [size], "isfreq": [False]},
    )

    spectrum = source.fft()

    assert spectrum.x.linear
    assert spectrum.x.units == ur.Hz
    np.testing.assert_allclose(
        spectrum.x.data,
        np.fft.fftshift(np.fft.fftfreq(size, d=dwell)),
        rtol=1e-12,
        atol=1e-12,
    )
    restored = spectrum.ifft()
    assert restored.meta.isfreq == [False]
    np.testing.assert_allclose(restored.data, data, atol=1e-12)
    assert restored.x.units == ur.s
    np.testing.assert_allclose(restored.x.data, time, rtol=1e-12)


def test_fft_ifft_roundtrip_matches_real_fft_time_axis():
    size = 60
    dwell = 187.4 / size
    time = (np.arange(size) + 0.5) * dwell
    data = np.random.default_rng(0).random((size, 3))
    source = NDDataset(
        data,
        coordset=[
            Coord(time, title="acquisition time", units="s", rounding=False),
            Coord.arange(3),
        ],
    )

    spectrum = source.fft(dim="y")
    restored = spectrum.ifft(dim="y")
    real_restored = scp.irfft(scp.rfft(source, dim="y"), dim="y")

    assert spectrum.y.units == ur.Hz
    np.testing.assert_allclose(
        spectrum.y.data,
        np.fft.fftshift(np.fft.fftfreq(size, d=dwell)),
        rtol=1e-13,
        atol=0,
    )
    assert restored.y.units == real_restored.y.units == ur.s
    assert restored.y.title == real_restored.y.title == source.y.title
    assert restored.x == source.x
    np.testing.assert_allclose(restored.y.data, time, rtol=1e-13)
    np.testing.assert_allclose(restored.y.data, real_restored.y.data, rtol=1e-13)
    np.testing.assert_allclose(restored.data, data, atol=1e-14)


def test_zero_filled_fft_keeps_an_exact_dc_bin():
    dwell = np.pi
    source = NDDataset(
        [1.0, 3.0, 2.0, 4.0],
        coordset=[Coord.arange(4, rounding=False) * (dwell * ur.s)],
    )

    spectrum = source.fft(size=6)

    expected = np.fft.fftshift(np.fft.fftfreq(6, d=dwell))
    np.testing.assert_allclose(spectrum.x.data, expected, rtol=1e-13, atol=0)


def test_zero_filled_fft_uses_the_original_step_for_a_fine_grid_at_large_offset():
    time = Coord.linspace(1e12, 1e12 + 0.0036, 13, units="s", rounding=False)
    source = NDDataset(np.arange(13.0), coordset=[time])

    spectrum = source.fft(size=16)

    expected = np.fft.fftshift(np.fft.fftfreq(16, d=time.spacing.magnitude))
    np.testing.assert_allclose(spectrum.x.data, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    ("end", "units", "size"),
    [(1.24e308, "ns", 3), (1e-309, "year", 5)],
)
def test_fft_preserves_frequency_bins_when_unit_arithmetic_would_overflow(
    end, units, size
):
    time = Coord.linspace(0.0, end, size, units=units, rounding=False)
    source = NDDataset(np.arange(size, dtype=float), coordset=[time])

    spectrum = source.fft()

    dwell_seconds = time.spacing.to("s").magnitude
    expected = np.fft.fftshift(np.fft.fftfreq(size, d=dwell_seconds))
    np.testing.assert_allclose(spectrum.x.data, expected, rtol=1e-13, atol=0)


def test_fft_preserves_frequency_bins_when_the_time_span_overflows():
    time = Coord.arange(-1, 2, rounding=False) * (1e308 * ur.ns)
    source = NDDataset([0.0, 1.0, 2.0], coordset=[time])

    spectrum = source.fft()
    restored = spectrum.ifft()

    expected = np.fft.fftshift(np.fft.fftfreq(3, d=1e299))
    np.testing.assert_allclose(spectrum.x.data, expected, rtol=1e-13, atol=0)
    assert restored.x.units == ur.ns
    assert restored.x.linear
    np.testing.assert_allclose(restored.x.data / 1e308, [-1, 0, 1], atol=1e-14)


def test_ifft_preserves_time_samples_when_the_frequency_span_overflows():
    dwell = 1e-308 / 3
    time = Coord.linspace(0.0, 2 * dwell, 3, units="s", rounding=False)
    source = NDDataset([0.0, 1.0, 2.0], coordset=[time])

    spectrum = source.fft()
    restored = spectrum.ifft()

    expected = np.fft.fftshift(np.fft.fftfreq(3, d=dwell))
    np.testing.assert_allclose(spectrum.x.data, expected, rtol=1e-13, atol=0)
    assert restored.x.units == ur.s
    np.testing.assert_allclose(restored.x.data / dwell, [0, 1, 2], atol=1e-14)


def test_ifft_restores_the_original_endpoint_at_the_float_limit():
    time = Coord.linspace(0.0, np.finfo(float).max, 4, units="ns", rounding=False)
    source = NDDataset(np.arange(4.0), coordset=[time])

    result = source.fft().ifft()

    assert result.x.linear
    np.testing.assert_array_equal(result.x.data, time.data)


def test_ifft_with_one_sample_uses_the_time_origin_without_computing_a_step():
    origin = -1.2e308
    time = Coord.arange(-1, 2, rounding=False) * (1.2e308 * ur.ns)
    source = NDDataset([0.0, 1.0, 2.0], coordset=[time])

    result = source.fft().ifft(size=1)

    assert result.x.units == ur.ns
    np.testing.assert_array_equal(result.x.data, [origin])


def test_ifft_preserves_resized_time_endpoints_when_the_step_overflows():
    time = Coord.arange(-1, 2, rounding=False) * (1.2e308 * ur.ns)
    source = NDDataset([0.0, 1.0, 2.0], coordset=[time])

    result = source.fft().ifft(size=2)

    assert result.x.units == ur.ns
    assert result.x.linear
    np.testing.assert_allclose(result.x.data, [-1.2e308, 6e307], rtol=1e-14)


@pytest.mark.parametrize(
    ("start", "end", "dc"),
    [(1.0, 1.0, np.nan), (0.0, 3e-309, 0.0)],
)
@pytest.mark.parametrize("units", [None, "s"])
def test_fft_preserves_nonfinite_bins_and_warnings(start, end, dc, units):
    coordinate = Coord.linspace(start, end, 4, rounding=False, units=units)
    source = NDDataset(np.arange(4.0), coordset=[coordinate])

    with pytest.warns(RuntimeWarning):
        spectrum = source.fft()

    np.testing.assert_array_equal(spectrum.x.data, [-np.inf, -np.inf, dc, np.inf])
    np.testing.assert_array_equal(
        spectrum.data, np.fft.fftshift(np.fft.fft(source.data))
    )


@pytest.mark.parametrize("direction", [-1, 1])
def test_ifft_restores_saved_time_origin_and_units_when_resizing(tmp_path, direction):
    size = 9
    inverse_size = 12
    origin = 10.25
    dwell = direction * 0.287123456
    time = origin + np.arange(size) * dwell
    source = NDDataset(
        np.arange(size, dtype=float),
        coordset=[Coord(time, units="ms", sigdigits=15)],
    )
    spectrum = source.fft()
    spectrum.x.ito("kHz")
    reloaded = NDDataset.load(spectrum.write(tmp_path / "spectrum.scp"))

    result = reloaded.ifft(size=inverse_size, inplace=True)

    assert result is reloaded
    assert result.x.units == ur.ms
    expected = origin + np.arange(inverse_size) * (dwell * size / inverse_size)
    np.testing.assert_allclose(result.x.data, expected, rtol=1e-13)
    np.testing.assert_allclose(
        result.data, _expected_ifft(spectrum, inverse_size), atol=1e-14
    )


def test_fft_rejects_an_irregular_time_axis(caplog):
    source = NDDataset(
        np.arange(4.0),
        coordset=[Coord([0.25, 0.5, 1.5, 2.0], units="s", rounding=False)],
    )

    result = source.fft()

    assert "only support linear coordinates" in caplog.text
    assert result.x == source.x
    np.testing.assert_array_equal(result.data, source.data)


@pytest.mark.parametrize("size", [8, np.int64(4)])
@pytest.mark.parametrize(
    ("origin", "dtype"),
    [(1_735_689_600_000_000_001, np.int64), (2**64 - 8, np.uint64)],
)
def test_ifft_restores_exact_integer_time_samples_near_epoch(size, origin, dtype):
    time = origin + np.arange(8, dtype=dtype)
    source = NDDataset(
        np.arange(8.0), coordset=[Coord(time, units="ns", rounding=False)]
    )

    spectrum = source.fft(size=np.int64(8))
    result = spectrum.ifft(size=size)

    assert result.x.units == ur.ns
    assert result.x.linear
    np.testing.assert_array_equal(result.x.data, time[:: 8 // size], strict=True)


def test_ifft_restores_exact_integer_time_origin_after_striding_frequency_bins():
    time = 1_735_689_600_000_000_001 + np.arange(8, dtype=np.int64)
    source = NDDataset(
        np.arange(8.0), coordset=[Coord(time, units="ns", rounding=False)]
    )

    spectrum = source.fft()[::2]
    restored = spectrum.ifft()

    assert restored.x.units == ur.ns
    np.testing.assert_array_equal(restored.x.data, time[:4], strict=True)


def test_ifft_restores_extended_precision_time_axis_after_save(tmp_path):
    origin = np.longdouble(1) + np.finfo(np.longdouble).eps
    time = origin + np.arange(8, dtype=np.longdouble) * np.longdouble(0.25)
    source = NDDataset(
        np.arange(8.0),
        coordset=[Coord(time, units="s", dtype=np.longdouble, rounding=False)],
    )

    spectrum = source.fft()
    reloaded = NDDataset.load(spectrum.write(tmp_path / "longdouble.scp"))
    restored = reloaded.ifft()

    assert restored.x.units == ur.s
    assert restored.x.data[0] == origin
    np.testing.assert_array_equal(restored.x.data, source.x.data, strict=True)
    np.testing.assert_allclose(restored.data, source.data, atol=1e-14)


def test_ifft_restores_linearity_of_fine_float_grid_with_large_offset():
    time = Coord.linspace(1e12, 1e12 + 0.0036, 13, units="s", rounding=False)
    source = NDDataset(np.arange(13.0), coordset=[time])

    result = source.fft().ifft()

    assert result.x.linear
    np.testing.assert_array_equal(result.x.data, time.data)


@pytest.mark.parametrize("step", [1, 1001])
def test_ifft_rejects_unrepresentable_resized_time_grid_inplace(step):
    time = 1_735_689_600_000_000_001 + step * np.arange(8, dtype=np.int64)
    source = NDDataset(
        np.arange(24.0).reshape(8, 3),
        coordset=[Coord(time, units="ns", rounding=False), Coord.arange(3)],
    )
    spectrum = source.fft(dim="y")
    before = spectrum.copy()

    with pytest.raises(ValueError, match="time grid cannot be represented"):
        spectrum.ifft(dim="y", size=5, inplace=True)

    assert spectrum.dims == before.dims
    assert spectrum.coordset == before.coordset
    assert spectrum.history_entries == before.history_entries
    np.testing.assert_array_equal(spectrum.data, before.data)


def test_fft_without_domain_metadata_keeps_generic_behavior():
    data = np.arange(8, dtype=float) + 1.0j * np.arange(8, 16, dtype=float)
    time = Coord.arange(8) * 0.25
    time.units = "s"
    source = NDDataset(data, coordset=[time])
    source.meta.td = [source.size]

    spectrum = source.fft()

    assert spectrum.shape == source.shape
    np.testing.assert_allclose(
        spectrum.data,
        np.fft.fftshift(np.fft.fft(source.data)),
    )
    assert "isfreq" not in source.meta


@pytest.mark.parametrize("size", [12, 6])
def test_ifft_size_controls_values_shape_and_coordinate(size):
    spectrum = _frequency_dataset()
    original_data = spectrum.data.copy()
    original_coordinate = spectrum.x.copy()

    result = spectrum.ifft(size=size)

    assert result.shape == (2, size)
    np.testing.assert_allclose(result.data, _expected_ifft(spectrum, size))
    _assert_time_coordinate(result, spectrum, size)
    np.testing.assert_array_equal(spectrum.data, original_data)
    assert spectrum.x == original_coordinate


def test_ifft_si_alias_controls_size():
    spectrum = _frequency_dataset()

    result = spectrum.ifft(si=12)

    assert result.shape == (2, 12)
    np.testing.assert_allclose(result.data, _expected_ifft(spectrum, 12))
    _assert_time_coordinate(result, spectrum, 12)


@pytest.mark.parametrize("size", [12, 6])
def test_ifft_resized_time_axis_preserves_known_frequency(size):
    frequencies = np.fft.fftshift(np.fft.fftfreq(8, d=0.25))
    spectrum_data = np.zeros(8, dtype=complex)
    spectrum_data[np.flatnonzero(np.isclose(frequencies, 0.5))[0]] = 1.0
    spectrum = NDDataset(
        spectrum_data,
        coordset=[Coord(frequencies, units="Hz", title="frequency")],
    )

    result = spectrum.ifft(size=size)

    time_step = result.x.spacing.to("s").magnitude
    phase_step = np.angle(result.data[1] / result.data[0])
    recovered_frequency = phase_step / (2.0 * np.pi * time_step)
    assert recovered_frequency == pytest.approx(0.5, rel=2.0e-4)


@pytest.mark.parametrize("inplace", [False, True])
def test_ifft_size_on_nonfinal_dimension_and_inplace(inplace):
    spectrum = _frequency_dataset(shape=(8, 3), transformed_axis=0)
    original = spectrum.copy()

    result = spectrum.ifft(dim="y", size=6, inplace=inplace)

    assert (result is spectrum) is inplace
    assert result.shape == (6, 3)
    np.testing.assert_allclose(result.data, _expected_ifft(original, 6, axis=0))
    _assert_time_coordinate(result, original, 6, dim="y")
    assert result.x == original.x
    if not inplace:
        np.testing.assert_array_equal(spectrum.data, original.data)
        assert spectrum.y == original.y
