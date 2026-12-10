"""
Continuous-function boundary shared by public helpers and private qualifications.

This boundary reuses the model kernels without constructing an estimator.
Intensity modes and Gaussian/Lorentzian width alternatives are exclusive.
All physical values are explicit. Bare magnitudes
use the declared axis/signal units in typed mode; quantities are converted on
copies. Unknown units are not dimensionless and affine units are excluded.

As in the historical helper boundary, a 1D dataset supplies its sole coordinate
when present, otherwise its data are abscissae. Dataset masks are retained;
masked coordinates must still be finite because the whole grid is evaluated.
Coord/dataset inputs return a new dataset with copied abscissae and masks.
Fallback abscissae are stored directly in a non-rounding coordinate, bypassing
Coord's approximate linearization as well as display rounding.
Numerical vectors return arrays, or quantities when explicit units are supplied.
Public helper dispatch keeps legacy calculations separate during deprecation.
No continuous DSL dialect is activated by this boundary.
Pseudo-Voigt takes an explicit Gaussian area fraction and one common FWHM.
Voigt takes Gaussian sigma and Lorentzian gamma, including either pure limit;
both zero is refused. No total Voigt FWHM or historical ratio is inferred.
"""

import math
from copy import deepcopy

import numpy as np
from scipy.special import dawsn
from scipy.special import wofz

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._continuous_profiles import _ContinuousPeak
from spectrochempy.analysis.curvefitting._continuous_profiles import _PseudoVoigtPeak
from spectrochempy.analysis.curvefitting._continuous_profiles import _VoigtAreaPeak
from spectrochempy.analysis.curvefitting._continuous_profiles import _VoigtHeightPeak
from spectrochempy.analysis.curvefitting._voigt_center import _moments
from spectrochempy.analysis.curvefitting._voigt_center import _VoigtCenterDensity
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity


def _magnitude(value, target, *, vector=False):
    factor = 1.0
    if isinstance(value, Quantity):
        if target is None:
            raise ValueError("Quantities require explicit axis_unit and signal_unit")
        factor = _factor(_unit(value.units), target)
        value = value.magnitude
    return (_vector if vector else _scalar)(value, factor)


def _one_parameter(options, kind):
    selected = [(name, value) for name, value in options if value is not None]
    if len(selected) != 1:
        raise ValueError(f"Supply exactly one {kind} value")
    return selected[0]


def _evaluate_profile(family, kernel, x, parameters, axis_unit, signal_unit):
    axis = signal = None
    if axis_unit is not None or signal_unit is not None:
        if axis_unit is None or signal_unit is None:
            raise ValueError("Declare both axis_unit and signal_unit")
        axis, signal = _unit(axis_unit), _unit(signal_unit)
    coord, mask, dims = None, False, None
    if isinstance(x, NDDataset):
        if x.ndim != 1:
            raise ValueError("Continuous functions require a 1D abscissa")
        dims = x.dims.copy()
        mask = deepcopy(x.mask)
        source = getattr(x, x.dims[0], None)
        if source is not None and not isinstance(source, Coord):
            raise ValueError(
                "Continuous functions require a single abscissa coordinate"
            )
        if source is None:
            coord = Coord(None, units=x.units, rounding=False)
            coord._data = _vector(x.data, 1.0)
        else:
            coord = source
    elif isinstance(x, Coord):
        coord = x
        mask = deepcopy(x.mask)
    if coord is not None:
        if axis is None and coord.units is not None:
            raise ValueError("Unit-bearing abscissae require explicit units")
        if axis is not None and coord.units is None:
            raise ValueError(
                "Abscissa units are unknown; declare dimensionless explicitly"
            )
        abscissae = _vector(coord.data, 1.0)
        values = _vector(
            abscissae, 1.0 if axis is None else _factor(_unit(coord.units), axis)
        )
    else:
        values = _magnitude(x, axis, vector=True)
    units = {
        "height": signal,
        "center": axis,
        "fwhm": axis,
        "sigma": axis,
        "gamma": axis,
    }
    if any(name == "area" for name, _ in parameters):
        units["area"] = None if signal is None else signal * axis
    if any(name == "gaussian_fraction" for name, _ in parameters):
        units["gaussian_fraction"] = None if axis is None else _unit("dimensionless")
    result = kernel(
        values, *(_magnitude(value, units[name]) for name, value in parameters)
    )
    if coord is not None:
        output = NDDataset(
            result,
            coordset=[coord],
            **({"dims": dims} if dims is not None else {}),
            mask=mask,
            units=signal,
            name=family,
            title="intensity",
        )
        result_coord = output.coord(output.dims[0])
        result_coord._data = abscissae.copy()
        result_coord._rounding = False
        result_coord._linear = False
        result_coord._sigdigits = 17
        result_coord._linearize_below = -1
        return output
    return result if signal is None else Quantity(result, signal)


def _evaluate_peak(family, x, center, intensities, widths, axis_unit, signal_unit):
    intensity, value = _one_parameter(intensities, "intensity")
    width, size = _one_parameter(widths, "width")
    return _evaluate_profile(
        family,
        _ContinuousPeak(family, intensity, width),
        x,
        ((intensity, value), ("center", center), (width, size)),
        axis_unit,
        signal_unit,
    )


def _gaussian(
    x,
    *,
    center,
    area=None,
    height=None,
    fwhm=None,
    sigma=None,
    axis_unit=None,
    signal_unit=None,
):
    """Evaluate the shared Gaussian kernel with explicit continuous conventions."""
    return _evaluate_peak(
        "gaussian",
        x,
        center,
        (("area", area), ("height", height)),
        (("fwhm", fwhm), ("sigma", sigma)),
        axis_unit,
        signal_unit,
    )


def _lorentzian(
    x,
    *,
    center,
    area=None,
    height=None,
    fwhm=None,
    gamma=None,
    axis_unit=None,
    signal_unit=None,
):
    """Evaluate the shared Lorentzian kernel with explicit continuous conventions."""
    return _evaluate_peak(
        "lorentzian",
        x,
        center,
        (("area", area), ("height", height)),
        (("fwhm", fwhm), ("gamma", gamma)),
        axis_unit,
        signal_unit,
    )


def _complex_lorentzian(
    x,
    *,
    center,
    height=None,
    area=None,
    fwhm=None,
    gamma=None,
    axis_unit=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    sign = _scalar(dispersion_sign, 1.0)
    if sign not in (-1, 1):
        raise ValueError("dispersion_sign must be -1 or +1")
    intensity, value = _one_parameter((("height", height), ("area", area)), "intensity")
    width_name, size = _one_parameter((("fwhm", fwhm), ("gamma", gamma)), "width")
    peak = _ContinuousPeak("lorentzian", intensity, width_name)

    def kernel(values, amplitude, position, width):
        absorption = peak(values, amplitude, position, width)
        height_value = (
            amplitude * peak._normalization / width
            if intensity == "area"
            else amplitude
        )
        try:
            with np.errstate(
                over="raise", invalid="raise", divide="raise", under="ignore"
            ):
                offset = (values - position) / width
                if width_name == "fwhm":
                    offset = 2 * offset
                central = np.abs(offset) <= 1
                dispersion = np.empty_like(offset)
                small = offset[central]
                dispersion[central] = height_value * small / (1 + small**2)
                large = offset[~central]
                dispersion[~central] = (height_value / large) / (1 + (1 / large) ** 2)
                lost_offset = (np.abs(offset) < np.finfo(float).tiny) & (
                    values != position
                )
                if lost_offset.any():
                    dispersion[lost_offset] = _scaled_product(
                        (
                            height_value,
                            values[lost_offset] - position,
                            2.0 if width_name == "fwhm" else 1.0,
                        ),
                        (width,),
                    )
        except FloatingPointError as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        if not np.isfinite(dispersion).all():
            raise ValueError("Continuous profile outside qualified numerical range")
        result = absorption.astype(complex)
        result.imag = sign * dispersion
        return result

    return _evaluate_profile(
        "complex_lorentzian",
        kernel,
        x,
        ((intensity, value), ("center", center), (width_name, size)),
        axis_unit,
        signal_unit,
    )


def _pseudovoigt(
    x,
    *,
    center,
    fwhm,
    gaussian_fraction,
    area=None,
    height=None,
    axis_unit=None,
    signal_unit=None,
):
    """Evaluate the shared pseudo-Voigt with an explicit Gaussian area fraction."""
    intensity, value = _one_parameter((("area", area), ("height", height)), "intensity")
    return _evaluate_profile(
        "pseudovoigt",
        _PseudoVoigtPeak(intensity),
        x,
        (
            (intensity, value),
            ("center", center),
            ("fwhm", fwhm),
            ("gaussian_fraction", gaussian_fraction),
        ),
        axis_unit,
        signal_unit,
    )


def _voigt(
    x,
    *,
    center,
    sigma,
    gamma,
    area=None,
    height=None,
    axis_unit=None,
    signal_unit=None,
):
    """Evaluate the shared Voigt convolution with explicit native widths."""
    intensity, value = _one_parameter((("area", area), ("height", height)), "intensity")
    kernel = _VoigtAreaPeak() if intensity == "area" else _VoigtHeightPeak()
    return _evaluate_profile(
        "voigt",
        kernel,
        x,
        ((intensity, value), ("center", center), ("sigma", sigma), ("gamma", gamma)),
        axis_unit,
        signal_unit,
    )


def _scaled_product(numerators, denominators):
    mantissa, exponent = 1.0, 0
    for value in numerators:
        part, power = np.frexp(value)
        mantissa = mantissa * part
        exponent = exponent + power
    for value in denominators:
        part, power = np.frexp(value)
        mantissa = mantissa / part
        exponent = exponent - power
    return np.ldexp(mantissa, exponent)


def _complex_channels(absorption, dispersion, sign):
    if not np.isfinite(dispersion).all():
        raise ValueError("Continuous profile outside qualified numerical range")
    result = absorption.astype(complex)
    result.imag = sign * dispersion
    return result


def _complex_sign(value):
    sign = _scalar(value, 1.0)
    if sign not in (-1, 1):
        raise ValueError("dispersion_sign must be -1 or +1")
    return sign


def _complex_gaussian(
    x,
    *,
    center,
    height=None,
    area=None,
    fwhm=None,
    sigma=None,
    axis_unit=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    sign = _complex_sign(dispersion_sign)
    intensity, value = _one_parameter((("height", height), ("area", area)), "intensity")
    width_name, size = _one_parameter((("fwhm", fwhm), ("sigma", sigma)), "width")
    peak = _ContinuousPeak("gaussian", intensity, width_name)

    def kernel(values, amplitude, position, width):
        absorption = peak(values, amplitude, position, width)
        try:
            with np.errstate(
                over="raise", invalid="raise", divide="raise", under="ignore"
            ):
                height_value = (
                    amplitude * peak._normalization / width
                    if intensity == "area"
                    else amplitude
                )
                offset = (values - position) / width
                offset = (
                    offset * math.sqrt(4 * math.log(2))
                    if width_name == "fwhm"
                    else offset / math.sqrt(2)
                )
                dispersion = height_value * ((2 / math.sqrt(math.pi)) * dawsn(offset))
                lost_offset = (np.abs(offset) < np.finfo(float).tiny) & (
                    values != position
                )
                if lost_offset.any():
                    factor = (
                        math.sqrt(4 * math.log(2))
                        if width_name == "fwhm"
                        else 1 / math.sqrt(2)
                    )
                    dispersion[lost_offset] = _scaled_product(
                        (
                            height_value,
                            values[lost_offset] - position,
                            factor,
                            2 / math.sqrt(math.pi),
                        ),
                        (width,),
                    )
        except FloatingPointError as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        return _complex_channels(absorption, dispersion, sign)

    return _evaluate_profile(
        "complex_gaussian",
        kernel,
        x,
        ((intensity, value), ("center", center), (width_name, size)),
        axis_unit,
        signal_unit,
    )


def _complex_voigt(
    x,
    *,
    center,
    sigma,
    gamma,
    height=None,
    area=None,
    axis_unit=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    sign = _complex_sign(dispersion_sign)
    intensity, value = _one_parameter((("height", height), ("area", area)), "intensity")
    peak = _VoigtAreaPeak() if intensity == "area" else _VoigtHeightPeak()

    def kernel(values, amplitude, position, gaussian_width, lorentzian_width):
        absorption = peak(values, amplitude, position, gaussian_width, lorentzian_width)
        if gaussian_width == 0:
            return _complex_lorentzian(
                values,
                center=position,
                gamma=lorentzian_width,
                dispersion_sign=sign,
                **{intensity: amplitude},
            )
        if lorentzian_width == 0:
            return _complex_gaussian(
                values,
                center=position,
                sigma=gaussian_width,
                dispersion_sign=sign,
                **{intensity: amplitude},
            )
        try:
            with np.errstate(
                over="raise", invalid="raise", divide="raise", under="ignore"
            ):
                area_value = (
                    amplitude
                    if intensity == "area"
                    else amplitude
                    / _VoigtCenterDensity()(gaussian_width, lorentzian_width)
                )
                offset = ((values - position) / gaussian_width) / math.sqrt(2)
                z = offset.astype(complex)
                z.imag = (lorentzian_width / gaussian_width) / math.sqrt(2)
                imaginary = wofz(z).imag
                dispersion = _scaled_product(
                    (area_value, imaginary),
                    (gaussian_width, math.sqrt(2 * math.pi)),
                )
                delta = values - position
                scale = max(gaussian_width, lorentzian_width)
                near_center = (np.abs(delta) <= scale * 1e-8) & (delta != 0)
                lost_offset = (np.abs(imaginary) < np.finfo(float).tiny) & near_center
                if np.any((imaginary == 0) & (delta != 0) & ~near_center):
                    raise ValueError(
                        "Continuous profile outside qualified numerical range"
                    )
                if lost_offset.any():
                    _, scale, moments = _moments(gaussian_width, lorentzian_width)
                    dispersion[lost_offset] = _scaled_product(
                        (area_value, delta[lost_offset], moments[1]), (scale, scale)
                    )
        except (FloatingPointError, OverflowError) as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        return _complex_channels(absorption, dispersion, sign)

    return _evaluate_profile(
        "complex_voigt",
        kernel,
        x,
        ((intensity, value), ("center", center), ("sigma", sigma), ("gamma", gamma)),
        axis_unit,
        signal_unit,
    )


def _complex_pseudovoigt(
    x,
    *,
    center,
    fwhm,
    gaussian_fraction,
    height=None,
    area=None,
    axis_unit=None,
    signal_unit=None,
    dispersion_sign=-1,
):
    sign = _complex_sign(dispersion_sign)
    intensity, value = _one_parameter((("height", height), ("area", area)), "intensity")
    peak = _PseudoVoigtPeak(intensity)

    def kernel(values, amplitude, position, width, fraction):
        absorption = peak(values, amplitude, position, width, fraction)
        if fraction == 0:
            return _complex_lorentzian(
                values,
                center=position,
                fwhm=width,
                dispersion_sign=sign,
                **{intensity: amplitude},
            )
        if fraction == 1:
            return _complex_gaussian(
                values,
                center=position,
                fwhm=width,
                dispersion_sign=sign,
                **{intensity: amplitude},
            )
        gh, lh = peak._mixed_heights(amplitude, width, fraction)
        gaussian = _complex_gaussian(
            values, center=position, fwhm=width, height=gh, dispersion_sign=1
        )
        lorentzian = _complex_lorentzian(
            values, center=position, fwhm=width, height=lh, dispersion_sign=1
        )
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                dispersion = gaussian.imag + lorentzian.imag
        except FloatingPointError as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        return _complex_channels(absorption, dispersion, sign)

    return _evaluate_profile(
        "complex_pseudovoigt",
        kernel,
        x,
        (
            (intensity, value),
            ("center", center),
            ("fwhm", fwhm),
            ("gaussian_fraction", gaussian_fraction),
        ),
        axis_unit,
        signal_unit,
    )
