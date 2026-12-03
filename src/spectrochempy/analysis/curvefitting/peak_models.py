"""Composable continuous profiles with explicit physical parameterizations."""

from copy import deepcopy

from spectrochempy.analysis.curvefitting._computed_model import _ComputedModel
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_area_model
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_height_model
from spectrochempy.analysis.curvefitting.model import Parameter

__all__ = ["GaussianModel", "LorentzianModel", "PseudoVoigtModel", "VoigtModel"]


def _choice(label, **values):
    selected = [(name, value) for name, value in values.items() if value is not None]
    if len(selected) != 1:
        raise ValueError(f"Choose exactly one explicit {label}: {', '.join(values)}")
    return selected[0]


class _PeakModel(_ComputedModel):
    def _initialize(self, prototype, initial):
        super().__init__(
            prototype._source_model,
            prototype._computed_quantities,
            expression_functions=prototype._expression_functions,
        )
        _, prefix, defaults = self._parts[0]
        units = (
            {}
            if self._unit_contracts is None
            else dict(self._unit_contracts[prefix][0])
        )
        for name, value in initial.items():
            if value is None:
                continue
            if isinstance(value, Parameter):
                if units and value.unit is None:
                    raise ValueError(
                        f"Typed parameter {prefix + name!r} requires an explicit unit"
                    )
                defaults[name] = deepcopy(value)
            else:
                defaults[name] = Parameter(value, unit=units.get(name))
        self._source_model._parts = deepcopy(self._parts)


class GaussianModel(_PeakModel):
    """
    Continuous Gaussian with explicit intensity and width initial values.

    Parameters
    ----------
    area, height : float or Parameter, optional
        Supply exactly one. Area is the signed integral over the real axis;
        height is the signed value at center. No intensity default is chosen.
    fwhm, sigma : float or Parameter, optional
        Supply exactly one. FWHM is sqrt(8*ln(2))*sigma, without rounding.
        A free width requires an explicitly chosen positive lower bound.
    center : float or Parameter, optional
        Supply here or with make_params before fitting; no center is inferred.
    prefix : str, optional
        Empty or a lowercase identifier ending in an underscore; unique per part.
    axis_unit, signal_unit : str or Unit, optional
        Both supplied or both absent. Scalar values use these kernel units;
        typed Parameters need explicit units, backend units and free references.

    Notes
    -----
    The other intensity and width are protected computed parameters, usable in
    explicit acyclic links and available in result.params. This continuous
    normalization differs from the published gaussian helper and COMMON profile,
    whose historical sampling conventions remain supported separately.
    """

    def __init__(
        self,
        *,
        area=None,
        height=None,
        fwhm=None,
        sigma=None,
        center=None,
        prefix="",
        axis_unit=None,
        signal_unit=None,
    ):
        intensity, initial_i = _choice("intensity", area=area, height=height)
        width, initial_w = _choice("width", fwhm=fwhm, sigma=sigma)
        self._initialize(
            _continuous_peak_model(
                "gaussian",
                intensity=intensity,
                width=width,
                prefix=prefix,
                axis_unit=axis_unit,
                signal_unit=signal_unit,
            ),
            {intensity: initial_i, width: initial_w, "center": center},
        )


class LorentzianModel(_PeakModel):
    """
    Continuous Lorentzian with explicit intensity and width initial values.

    Supply exactly one of area (signed integral) and height (signed center value),
    and exactly one of fwhm and gamma (HWHM, so fwhm=2*gamma). Supply center here
    or through make_params. There are no physical defaults; a free width needs
    an explicit min > 0. Prefix and the complete axis_unit/signal_unit pair
    follow GaussianModel. Alternative intensity and width are protected computed
    parameters usable in explicit acyclic links. Published helpers and COMMON
    retain their historical conventions.
    """

    def __init__(
        self,
        *,
        area=None,
        height=None,
        fwhm=None,
        gamma=None,
        center=None,
        prefix="",
        axis_unit=None,
        signal_unit=None,
    ):
        intensity, initial_i = _choice("intensity", area=area, height=height)
        width, initial_w = _choice("width", fwhm=fwhm, gamma=gamma)
        self._initialize(
            _continuous_peak_model(
                "lorentzian",
                intensity=intensity,
                width=width,
                prefix=prefix,
                axis_unit=axis_unit,
                signal_unit=signal_unit,
            ),
            {intensity: initial_i, width: initial_w, "center": center},
        )


class PseudoVoigtModel(_PeakModel):
    """
    Continuous pseudo-Voigt with a common FWHM and a Gaussian area fraction.

    Supply exactly one of area and height, plus fwhm and gaussian_fraction.
    The fraction weights unit-area Gaussian and Lorentzian densities even when
    height is the input. No mixture or physical value is defaulted. A free
    fraction needs explicit bounds within [0,1]; a free FWHM needs min > 0.
    Supply center here or in make_params. Prefix and axis_unit/signal_unit
    follow GaussianModel. The alternative intensity is protected and linkable.
    There is no pseudo-Voigt sigma. Published helpers/COMMON are unchanged.
    """

    def __init__(
        self,
        *,
        area=None,
        height=None,
        fwhm,
        gaussian_fraction,
        center=None,
        prefix="",
        axis_unit=None,
        signal_unit=None,
    ):
        intensity, initial_i = _choice("intensity", area=area, height=height)
        if fwhm is None or gaussian_fraction is None:
            raise ValueError(
                "fwhm and gaussian_fraction require explicit initial values"
            )
        self._initialize(
            _continuous_peak_model(
                "pseudovoigt",
                intensity=intensity,
                width="fwhm",
                prefix=prefix,
                axis_unit=axis_unit,
                signal_unit=signal_unit,
            ),
            {
                intensity: initial_i,
                "fwhm": fwhm,
                "gaussian_fraction": gaussian_fraction,
                "center": center,
            },
        )


class VoigtModel(_PeakModel):
    """
    Continuous Voigt convolution with explicit Gaussian sigma and Lorentz gamma.

    Supply exactly one of area and height, plus sigma and gamma, and center here
    or in make_params. Area is the signed integral; height is the signed value
    at center. Free widths require explicit min > 0. A fixed or linked width may
    be zero for a pure profile, but both zero is invalid. No physical defaults,
    mixture fraction or total FWHM are supplied. Prefix and axis_unit/signal_unit
    follow GaussianModel. The alternative intensity and gaussian_fwhm and
    lorentzian_fwhm are protected computed nodes, usable in acyclic links.
    Nonrepresentable intermediate densities/conversions are rejected, without
    extended-range rescue. Historical helpers/COMMON are unchanged.
    """

    def __init__(
        self,
        *,
        area=None,
        height=None,
        sigma,
        gamma,
        center=None,
        prefix="",
        axis_unit=None,
        signal_unit=None,
    ):
        intensity, initial_i = _choice("intensity", area=area, height=height)
        if sigma is None or gamma is None:
            raise ValueError("sigma and gamma require explicit initial values")
        factory = _voigt_area_model if intensity == "area" else _voigt_height_model
        self._initialize(
            factory(prefix=prefix, axis_unit=axis_unit, signal_unit=signal_unit),
            {intensity: initial_i, "sigma": sigma, "gamma": gamma, "center": center},
        )
