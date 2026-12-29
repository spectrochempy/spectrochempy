# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Module holding the definitions of all the various models."""

from functools import wraps

import numpy as np

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity

_GAUSSIAN_WIDTH_PER_SIGMA = 2.3548

__all__ = [
    "polynomial",
    "polynomialbaseline",
    "gaussian",
    "gaussianmodel",
    "lorentzian",
    "complex_lorentzian",
    "complex_gaussian",
    "complex_voigt",
    "complex_pseudovoigt",
    "lorentzianmodel",
    "pseudovoigt",
    "pseudovoigtmodel",
    "voigt",
    "voigtmodel",
    "asymmetricvoigt",
    "asymmetricvoigtmodel",
    "sigmoid",
    "sigmoidmodel",
]


def _axis_offsets(values, center):
    if values.dtype.kind in "iu":
        return (values.astype(object) - int(center)).astype(float)
    return values - center


def _profile_step(x, options):
    if "_integer_axis_step" in options:
        return options["_integer_axis_step"]
    return abs(x[1] - x[0])


def make_units_compatibility(func):
    """Take into account the input features (units, type...)."""

    def _convert_to_units(arg, x_units):
        if isinstance(arg, Quantity):
            arg.ito(x_units)  # eventually convert units and rescale
        # set units to those of x
        elif x_units is not None:
            arg = arg * x_units
        else:
            # do not take into account unit of arg
            return arg
        return arg.magnitude

    @wraps(func)
    def wrapper(cls, xinput, *args, **kwargs):
        returntype = "ndarray"
        x = xinput.copy()

        x_units = None
        if hasattr(xinput, "units"):
            x_units = xinput.units
            if isinstance(xinput, Coord):
                x = xinput.data
                returntype = "NDDataset"
            else:
                x = xinput.m

        # get args or their equivalent in kwargs and eventually convert units.
        newargs = []

        for index, param in enumerate(cls.args):
            newargs.append(kwargs.get(param, args[index] if len(args) > index else 0))

        for index, arg in enumerate(newargs):
            # adapt units
            if cls.args[index] in ["width", "pos"]:
                # implicit units: those of x else rescale
                newargs[index] = _convert_to_units(arg, x_units)

        extra_kwargs = {k: v for k, v in kwargs.items() if k not in cls.args}
        if (
            returntype == "NDDataset"
            and x.size
            and x.dtype.kind in "iu"
            and "pos" in cls.args
        ):
            # Center near the peak before converting; a distant origin can
            # erase a fractional position even though the samples are exact.
            index = cls.args.index("pos")
            position = np.asarray(newargs[index])
            if x.size > 1:
                extra_kwargs["_integer_axis_step"] = abs(int(x[1]) - int(x[0]))
            if position.ndim == 0:
                position = position.item()
                finite = isinstance(position, int) or np.isfinite(position)
                origin = int(position) if finite else int(x[0])
                x = _axis_offsets(x, origin)
                newargs[index] = position - origin
            elif position.dtype.kind in "iu":
                x = (x.astype(object) - position.astype(object)).astype(float)
                newargs[index] = 0.0
            elif position.dtype.kind == "f":
                origins = np.array(
                    [
                        int(value) if np.isfinite(value) else 0
                        for value in position.flat
                    ],
                    dtype=object,
                ).reshape(position.shape)
                x = (x.astype(object) - origins).astype(float)
                newargs[index] = (position.astype(object) - origins).astype(float)
            else:
                origin = int(x[0])
                x = _axis_offsets(x, origin)
                newargs[index] = (np.asarray(position, dtype=object) - origin).astype(
                    float
                )

        ampl_units = None
        if hasattr(newargs[0], "units"):
            ampl_units = newargs[0].units
            newargs[0] = newargs[0].m

        _data = func(cls, x, *newargs, **extra_kwargs)

        if returntype == "NDDataset":
            res = NDDataset(_data, units=ampl_units)
            res.x = Coord(xinput)
            res.name = cls.__class__.__name__.split("model")[0]
            res.title = "intensity"

        else:
            res = _data
            if ampl_units:
                res = res * ampl_units

        return res

    return wrapper


def _evaluate_model(model, x, name=None, **kwargs):
    """Evaluate a 1D model with ergonomic top-level helpers."""
    if isinstance(x, NDDataset):
        if x.ndim != 1:
            raise ValueError("Shape helpers expect a 1D abscissa")
        coord = getattr(x, x.dims[0], None)
        x = coord.copy() if coord is not None else Coord(x.data, units=x.units)

    result = model().f(x, **kwargs)
    if isinstance(result, NDDataset) and name is not None:
        result.name = name
    return result


def polynomial(x, offset=0.0, slope=0.0, ampl=1.0, **kwargs):
    """
    Return a 1D polynomial profile.

    This helper evaluates a centered polynomial using the same parameterization
    as the ``polynomialbaseline`` fitting shape, while also allowing an
    optional constant offset and linear slope for convenient signal
    construction.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        Abscissa values.
    offset : float, optional
        Constant offset added to the profile.
    slope : float, optional
        Linear slope applied around the centre of *x*.
    ampl : float, optional
        Global scaling factor applied to the polynomial terms.
    **kwargs
        Polynomial coefficients such as ``c_2=...``, ``c_3=...``, etc.
    """
    result = _evaluate_model(
        polynomialbaseline,
        x,
        name="polynomial",
        ampl=ampl,
        **kwargs,
    )

    if offset == 0.0 and slope == 0.0:
        return result

    xcoord = x
    if isinstance(xcoord, NDDataset):
        if xcoord.ndim != 1:
            raise ValueError("Shape helpers expect a 1D abscissa")
        coord = getattr(xcoord, xcoord.dims[0], None)
        xcoord = (
            coord.copy()
            if coord is not None
            else Coord(xcoord.data, units=xcoord.units)
        )

    xvalues = xcoord.data if isinstance(xcoord, Coord) else np.asarray(xcoord)

    xcentered = _axis_offsets(xvalues, xvalues[len(xvalues) // 2])
    linear = offset + slope * xcentered
    return result + linear


class _ProfileUnspecified:
    def __repr__(self):
        return "unspecified"


_PROFILE_UNSPECIFIED = _ProfileUnspecified()


def _profile_function(family, model, x, legacy, continuous, unknown):
    if unknown:
        raise TypeError(f"Unexpected {family} parameters: {', '.join(sorted(unknown))}")
    old = {k: v for k, v in legacy.items() if v is not _PROFILE_UNSPECIFIED}
    new = {k: v for k, v in continuous.items() if v is not _PROFILE_UNSPECIFIED}
    if old and new:
        raise TypeError("Do not mix legacy and continuous profile parameters")
    if new:
        if "center" not in new:
            raise TypeError("Continuous profiles require an explicit center")
        groups = [("height", "area")]
        if family == "gaussian":
            groups.append(("sigma", "fwhm"))
        elif family == "lorentzian":
            groups.append(("gamma", "fwhm"))
        else:
            for name in (
                ("fwhm", "gaussian_fraction")
                if family == "pseudovoigt"
                else ("sigma", "gamma")
            ):
                if name not in new:
                    raise TypeError(f"Continuous {family} requires an explicit {name}")
        for group in groups:
            if sum(name in new for name in group) != 1:
                raise TypeError(f"Supply exactly one of {' or '.join(group)}")
        from spectrochempy.analysis.curvefitting import _profile_functions

        return getattr(_profile_functions, "_" + family)(x, **new)
    from spectrochempy.utils.decorators import warn_deprecated

    warn_deprecated(
        family,
        subject=f"The legacy parameter convention of `scp.{family}`",
        kind="",
        policy=True,
        extra_msg="Use explicit center, height or area, and the continuous profile widths. "
        "No removal version is scheduled; legacy ampl/width/normalized are not physical aliases.",
        stacklevel=4,
    )
    defaults = {"ampl": 1.0, "pos": 0.0, "width": 1.0, "normalized": True}
    if "ratio" in legacy:
        defaults["ratio"] = 0.5
    return _evaluate_model(model, x, name=family, **{**defaults, **old})


def gaussian(
    x,
    ampl=_PROFILE_UNSPECIFIED,
    pos=_PROFILE_UNSPECIFIED,
    width=_PROFILE_UNSPECIFIED,
    normalized=_PROFILE_UNSPECIFIED,
    *,
    center=_PROFILE_UNSPECIFIED,
    height=_PROFILE_UNSPECIFIED,
    area=_PROFILE_UNSPECIFIED,
    sigma=_PROFILE_UNSPECIFIED,
    fwhm=_PROFILE_UNSPECIFIED,
    axis_unit=_PROFILE_UNSPECIFIED,
    signal_unit=_PROFILE_UNSPECIFIED,
    **kwargs,
):
    """
    Return a Gaussian profile with explicit continuous conventions.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        One-dimensional abscissae. A dataset uses its coordinate when present,
        otherwise its data. Continuous SCP inputs retain coordinates and masks.
    center : float or Quantity
        Explicit peak center in the axis unit.
    height, area : float or Quantity, optional
        Supply exactly one signed intensity: height at center or continuous
        integral over the real line. No sampling-step normalization is applied.
    sigma, fwhm : float or Quantity, optional
        Supply exactly one: sigma (standard deviation) or exact fwhm.
        Physical values are explicit and use the same kernels as fitting models.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require this complete
        multiplicative contract; unknown and affine units are refused.
    ampl, pos, width, normalized : optional
        Deprecated historical convention. Positional calls and omitted legacy
        defaults retain their historical results with DeprecationWarning.
        Do not combine any historical parameter with continuous keywords.
        Legacy Gaussian sigma is width/2.3548; normalized=True includes the
        first grid step and ampl is not an alias for continuous area.
    **kwargs
        Unknown parameters are rejected in both conventions.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Continuous numerical inputs return arrays (quantities in typed mode);
        Coord and dataset inputs return an independent dataset. Historical
        calls retain their historical return contract.

    Notes
    -----
    Legacy parameters remain supported during deprecation; no removal version
    is scheduled. Historical COMMON shapes and Optimize options are unchanged.
    See the Python models guide for the conventions and migration examples.
    """
    return _profile_function(
        "gaussian",
        gaussianmodel,
        x,
        {"ampl": ampl, "pos": pos, "width": width, "normalized": normalized},
        {
            "center": center,
            "height": height,
            "area": area,
            "sigma": sigma,
            "fwhm": fwhm,
            "axis_unit": axis_unit,
            "signal_unit": signal_unit,
        },
        kwargs,
    )


def lorentzian(
    x,
    ampl=_PROFILE_UNSPECIFIED,
    pos=_PROFILE_UNSPECIFIED,
    width=_PROFILE_UNSPECIFIED,
    normalized=_PROFILE_UNSPECIFIED,
    *,
    center=_PROFILE_UNSPECIFIED,
    height=_PROFILE_UNSPECIFIED,
    area=_PROFILE_UNSPECIFIED,
    gamma=_PROFILE_UNSPECIFIED,
    fwhm=_PROFILE_UNSPECIFIED,
    axis_unit=_PROFILE_UNSPECIFIED,
    signal_unit=_PROFILE_UNSPECIFIED,
    **kwargs,
):
    """
    Return a Lorentzian profile with explicit continuous conventions.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        One-dimensional abscissae. A dataset uses its coordinate when present,
        otherwise its data. Continuous SCP inputs retain coordinates and masks.
    center : float or Quantity
        Explicit peak center in the axis unit.
    height, area : float or Quantity, optional
        Supply exactly one signed intensity: height at center or continuous
        integral over the real line. No sampling-step normalization is applied.
    gamma, fwhm : float or Quantity, optional
        Supply exactly one: gamma (HWHM) or exact fwhm.
        Physical values are explicit and use the same kernels as fitting models.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require this complete
        multiplicative contract; unknown and affine units are refused.
    ampl, pos, width, normalized : optional
        Deprecated historical convention. Positional calls and omitted legacy
        defaults retain their historical results with DeprecationWarning.
        Do not combine any historical parameter with continuous keywords.
        Legacy Gaussian sigma is width/2.3548; normalized=True includes the
        first grid step and ampl is not an alias for continuous area.
    **kwargs
        Unknown parameters are rejected in both conventions.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Continuous numerical inputs return arrays (quantities in typed mode);
        Coord and dataset inputs return an independent dataset. Historical
        calls retain their historical return contract.

    Notes
    -----
    Legacy parameters remain supported during deprecation; no removal version
    is scheduled. Historical COMMON shapes and Optimize options are unchanged.
    See the Python models guide for the conventions and migration examples.
    """
    return _profile_function(
        "lorentzian",
        lorentzianmodel,
        x,
        {"ampl": ampl, "pos": pos, "width": width, "normalized": normalized},
        {
            "center": center,
            "height": height,
            "area": area,
            "gamma": gamma,
            "fwhm": fwhm,
            "axis_unit": axis_unit,
            "signal_unit": signal_unit,
        },
        kwargs,
    )


def complex_lorentzian(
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
    r"""
    Return a complex Lorentzian with continuous absorption conventions.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        Finite real 1D abscissae, including descending or irregular grids.
        A dataset supplies its coordinate, or its data if no coordinate exists.
    center : float or Quantity
        Continuous peak center, in the axis unit.
    height, area : float or Quantity, optional
        Supply exactly one signed intensity. Height is the real absorption
        at the continuous center; area is its integral over the real line,
        before any phase rotation. No sampling-step normalization is applied.
    fwhm, gamma : float or Quantity, optional
        Supply exactly one positive width: absorption FWHM or HWHM (gamma).
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither, as for the continuous real profile helpers.
        Unit-bearing inputs require the complete multiplicative unit contract.
        Bare parameters use these units; area uses signal times axis.
    dispersion_sign : {-1, +1}, optional, default=-1
        Sign of the imaginary dispersion for x greater than center. Coordinate
        order does not change this convention. Booleans are refused.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Numerical inputs return complex arrays, or quantities in typed mode.
        Coord/dataset inputs return an independent complex dataset with copied
        coordinates and masks. Source values and metadata are not modified.

    Notes
    -----
    With u = (x - center) / gamma, the result is
    ``height * (1 + 1j * dispersion_sign * u) / (1 + u**2)``.
    The default is therefore ``height / (1 + 1j * u)``. The imaginary
    component is the dispersive partner, not zero padding of a real profile.
    ``area`` describes only the real absorption, not an absolute integral of
    the complex response. Its dispersive tail is not absolutely integrable.
    Phase rotation and domain-specific metadata are separate operations.
    This helper performs no FFT, referencing, baseline correction or NMR
    metadata inference.
    The numerical range is the same qualified range as the real Lorentzian;
    nonfinite intermediates are refused.

    See Also
    --------
    lorentzian : Real Lorentzian, with the same continuous intensity modes.
    """
    from spectrochempy.analysis.curvefitting._profile_functions import (
        _complex_lorentzian,
    )

    return _complex_lorentzian(
        x,
        center=center,
        height=height,
        area=area,
        fwhm=fwhm,
        gamma=gamma,
        axis_unit=axis_unit,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
    )


def complex_gaussian(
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
    r"""
    Return a Gaussian absorption with its continuous dispersive partner.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        Finite real 1D abscissae, including descending or irregular grids.
        A dataset supplies its coordinate, or its data if none exists.
    center : float or Quantity
        Explicit continuous center, in the axis unit.
    height, area : float or Quantity, optional
        Exactly one signed intensity: real absorption at center, or its
        continuous real-line integral before phase rotation.
    fwhm, sigma : float or Quantity, optional
        Exactly one positive absorption FWHM or Gaussian standard deviation.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require both units.
    dispersion_sign : {-1, +1}, optional, default=-1
        Dispersion sign above the center, independent of coordinate order.
        Booleans are refused.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Complex array, quantity in typed mode, or independent dataset with
        copied coordinates and masks. Source values and metadata are unchanged.

    Notes
    -----
    With t = (x-center)/(sigma*sqrt(2)), absorption is H*exp(-t**2)
    and dispersion is dispersion_sign*H*2/sqrt(pi)*Dawson(t).
    No periodic or grid-dependent numerical Hilbert transform is used.
    Area describes the real absorption only; the dispersive tail is not
    absolutely integrable. No sampling-step normalization, phase rotation or
    domain metadata inference is applied. The real helper's qualified numerical
    range is retained; nonfinite dispersive intermediates are also refused.

    See Also
    --------
    gaussian : Real absorption with the same intensity and width modes.
    complex_lorentzian : Complex Lorentzian and shared input conventions.
    """
    from spectrochempy.analysis.curvefitting._profile_functions import _complex_gaussian

    return _complex_gaussian(
        x,
        center=center,
        height=height,
        area=area,
        fwhm=fwhm,
        sigma=sigma,
        axis_unit=axis_unit,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
    )


def complex_voigt(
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
    r"""
    Return complex Voigt absorption and dispersion with explicit widths.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        Finite real 1D abscissae, including descending or irregular grids.
        A dataset supplies its coordinate, or its data if none exists.
    center : float or Quantity
        Explicit continuous center, in the axis unit.
    sigma, gamma : float or Quantity
        Gaussian standard deviation and Lorentzian HWHM. Nonnegative,
        not both zero. No total Voigt FWHM or mixture fraction is inferred.
    height, area : float or Quantity, optional
        Exactly one signed intensity: real absorption at center or its
        continuous real-line integral before phase rotation.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require both units.
    dispersion_sign : {-1, +1}, optional, default=-1
        Dispersion sign above the center, independent of coordinate order.
        Booleans are refused.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Complex array, quantity in typed mode, or independent dataset with
        copied coordinates and masks. Source values and metadata are unchanged.

    Notes
    -----
    For positive sigma and gamma, use the Faddeeva response at
    z = ((x-center)+1j*gamma)/(sigma*sqrt(2)), scaled to the requested
    absorption intensity. The default negative dispersion is the conjugate
    of that response. Zero gamma gives the complex Gaussian; zero sigma
    gives the complex Lorentzian, with the same intensity mode.
    Area describes only the real absorption, not the absolute integral of
    the complex response. No sampling-step normalization, phase rotation
    or domain metadata inference is applied. The real helper's qualified
    numerical range is retained; nonfinite dispersive intermediates are
    also refused, including width ratios outside floating-point range.

    See Also
    --------
    voigt : Real absorption with the same native widths.
    complex_gaussian, complex_lorentzian : Pure limits.
    """
    from spectrochempy.analysis.curvefitting._profile_functions import _complex_voigt

    return _complex_voigt(
        x,
        center=center,
        sigma=sigma,
        gamma=gamma,
        height=height,
        area=area,
        axis_unit=axis_unit,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
    )


def complex_pseudovoigt(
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
    r"""
    Return a coherent complex Gaussian/Lorentzian area-fraction mixture.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        Finite real 1D abscissae, including descending or irregular grids.
        A dataset supplies its coordinate, or its data if none exists.
    center : float or Quantity
        Explicit continuous center, in the axis unit.
    fwhm : float or Quantity
        Positive common absorption FWHM of both components.
    gaussian_fraction : float or dimensionless Quantity
        Gaussian area fraction in [0, 1], including when using height.
        It is not a height fraction or a Voigt convolution width ratio.
    height, area : float or Quantity, optional
        Exactly one signed intensity: total real absorption at center or
        its continuous real-line integral before phase rotation.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require both units.
    dispersion_sign : {-1, +1}, optional, default=-1
        Common dispersion sign above the center, independent of grid order.
        Booleans are refused.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Complex array, quantity in typed mode, or independent dataset with
        copied coordinates and masks. Source values and metadata are unchanged.

    Notes
    -----
    Both absorption and dispersion use the same component area weights.
    Fractions zero and one give the complex Lorentzian and Gaussian.
    This is a linear mixture, not the Voigt convolution. Area describes
    only the real absorption; the dispersive tail is not absolutely integrable.
    No sampling-step normalization, phase rotation or domain metadata
    inference is applied. The real helper's qualified numerical range is
    retained; nonfinite dispersive intermediates are also refused.

    See Also
    --------
    pseudovoigt : Real absorption with the same area-fraction convention.
    complex_gaussian, complex_lorentzian : Pure components.
    """
    from spectrochempy.analysis.curvefitting._profile_functions import (
        _complex_pseudovoigt,
    )

    return _complex_pseudovoigt(
        x,
        center=center,
        fwhm=fwhm,
        gaussian_fraction=gaussian_fraction,
        height=height,
        area=area,
        axis_unit=axis_unit,
        signal_unit=signal_unit,
        dispersion_sign=dispersion_sign,
    )


def pseudovoigt(
    x,
    ampl=_PROFILE_UNSPECIFIED,
    pos=_PROFILE_UNSPECIFIED,
    width=_PROFILE_UNSPECIFIED,
    ratio=_PROFILE_UNSPECIFIED,
    normalized=_PROFILE_UNSPECIFIED,
    *,
    center=_PROFILE_UNSPECIFIED,
    height=_PROFILE_UNSPECIFIED,
    area=_PROFILE_UNSPECIFIED,
    fwhm=_PROFILE_UNSPECIFIED,
    gaussian_fraction=_PROFILE_UNSPECIFIED,
    axis_unit=_PROFILE_UNSPECIFIED,
    signal_unit=_PROFILE_UNSPECIFIED,
    **kwargs,
):
    """
    Return a pseudo-Voigt profile with explicit continuous conventions.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        One-dimensional abscissae. A dataset uses its coordinate when present,
        otherwise its data. Continuous SCP inputs retain coordinates and masks.
    center : float or Quantity
        Explicit peak center in the axis unit.
    height, area : float or Quantity, optional
        Supply exactly one signed intensity: height at center or continuous
        integral over the real line. No sampling-step normalization is applied.
    fwhm, gaussian_fraction : float or Quantity, optional
        Supply one exact common fwhm and a Gaussian area fraction in [0, 1].
        Physical values are explicit and use the same kernels as fitting models.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require this complete
        multiplicative contract; unknown and affine units are refused.
    ampl, pos, width, ratio, normalized : optional
        Deprecated historical convention. Positional calls and omitted legacy
        defaults retain their historical results with DeprecationWarning.
        Do not combine any historical parameter with continuous keywords.
        Legacy Gaussian sigma is width/2.3548; normalized=True includes the
        first grid step and ampl is not an alias for continuous area.
    **kwargs
        Unknown parameters are rejected in both conventions.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Continuous numerical inputs return arrays (quantities in typed mode);
        Coord and dataset inputs return an independent dataset. Historical
        calls retain their historical return contract.

    Notes
    -----
    Legacy parameters remain supported during deprecation; no removal version
    is scheduled. Historical COMMON shapes and Optimize options are unchanged.
    See the Python models guide for the conventions and migration examples.
    """
    return _profile_function(
        "pseudovoigt",
        pseudovoigtmodel,
        x,
        {
            "ampl": ampl,
            "pos": pos,
            "width": width,
            "ratio": ratio,
            "normalized": normalized,
        },
        {
            "center": center,
            "height": height,
            "area": area,
            "fwhm": fwhm,
            "gaussian_fraction": gaussian_fraction,
            "axis_unit": axis_unit,
            "signal_unit": signal_unit,
        },
        kwargs,
    )


def voigt(
    x,
    ampl=_PROFILE_UNSPECIFIED,
    pos=_PROFILE_UNSPECIFIED,
    width=_PROFILE_UNSPECIFIED,
    ratio=_PROFILE_UNSPECIFIED,
    normalized=_PROFILE_UNSPECIFIED,
    *,
    center=_PROFILE_UNSPECIFIED,
    height=_PROFILE_UNSPECIFIED,
    area=_PROFILE_UNSPECIFIED,
    sigma=_PROFILE_UNSPECIFIED,
    gamma=_PROFILE_UNSPECIFIED,
    axis_unit=_PROFILE_UNSPECIFIED,
    signal_unit=_PROFILE_UNSPECIFIED,
    **kwargs,
):
    """
    Return a Voigt profile with explicit continuous conventions.

    Parameters
    ----------
    x : array-like, Coord or NDDataset
        One-dimensional abscissae. A dataset uses its coordinate when present,
        otherwise its data. Continuous SCP inputs retain coordinates and masks.
    center : float or Quantity
        Explicit peak center in the axis unit.
    height, area : float or Quantity, optional
        Supply exactly one signed intensity: height at center or continuous
        integral over the real line. No sampling-step normalization is applied.
    sigma, gamma : float or Quantity, optional
        Supply both Gaussian sigma and Lorentzian gamma of convolution. Either
        may be zero, but not both; no total Voigt FWHM is defined.
        Physical values are explicit and use the same kernels as fitting models.
    axis_unit, signal_unit : str or Unit, optional
        Declare both or neither. Bare values use these computation units;
        area uses signal times axis. Unit-bearing inputs require this complete
        multiplicative contract; unknown and affine units are refused.
    ampl, pos, width, ratio, normalized : optional
        Deprecated historical convention. Positional calls and omitted legacy
        defaults retain their historical results with DeprecationWarning.
        Do not combine any historical parameter with continuous keywords.
        Legacy Gaussian sigma is width/2.3548; normalized=True includes the
        first grid step and ampl is not an alias for continuous area.
    **kwargs
        Unknown parameters are rejected in both conventions.

    Returns
    -------
    numpy.ndarray, Quantity or NDDataset
        Continuous numerical inputs return arrays (quantities in typed mode);
        Coord and dataset inputs return an independent dataset. Historical
        calls retain their historical return contract.

    Notes
    -----
    Legacy parameters remain supported during deprecation; no removal version
    is scheduled. Historical COMMON shapes and Optimize options are unchanged.
    See the Python models guide for the conventions and migration examples.
    """
    return _profile_function(
        "voigt",
        voigtmodel,
        x,
        {
            "ampl": ampl,
            "pos": pos,
            "width": width,
            "ratio": ratio,
            "normalized": normalized,
        },
        {
            "center": center,
            "height": height,
            "area": area,
            "sigma": sigma,
            "gamma": gamma,
            "axis_unit": axis_unit,
            "signal_unit": signal_unit,
        },
        kwargs,
    )


def asymmetricvoigt(
    x, ampl=1.0, pos=0.0, width=1.0, ratio=0.5, asym=0.0, normalized=True, **kwargs
):
    """
    Return an asymmetric Voigt profile.

    Parameters
    ----------
    x : array-like or Coord
        Abscissa values.
    ampl : float, optional
        Amplitude. When *normalized* is ``True`` (default) this scales the
        area under the curve. When *normalized* is ``False`` this is the peak
        height.
    pos : float, optional
        Position of the peak centre.
    width : float, optional
        Full width at half maximum (FWHM).
    ratio : float, optional
        Ratio of Gaussian to Lorentzian character.
    asym : float, optional
        Asymmetry parameter. ``0`` (default) gives the symmetric Voigt profile.
        A positive value broadens the low-*x* side of the peak and narrows the
        high-*x* side; a negative value does the opposite: the profile for
        ``asym = -a`` is the mirror image, about *pos*, of the profile for
        ``+a``.
    normalized : bool, optional
        If ``True`` (default) the profile is normalized so that its integral
        is approximately *ampl*. If ``False`` the peak value is exactly
        *ampl*.
    **kwargs
        Additional keyword arguments forwarded to the model evaluator.
    """
    return _evaluate_model(
        asymmetricvoigtmodel,
        x,
        name="asymmetricvoigt",
        ampl=ampl,
        pos=pos,
        width=width,
        ratio=ratio,
        asym=asym,
        normalized=normalized,
        **kwargs,
    )


def sigmoid(x, ampl=1.0, pos=0.0, asym=1.0, **kwargs):
    """Return a sigmoid profile."""
    return _evaluate_model(
        sigmoidmodel, x, name="sigmoid", ampl=ampl, pos=pos, asym=asym, **kwargs
    )


############
#          #
#    1D    #
#          #
############


# ======================================================================================
# PolynomialBaseline
# ======================================================================================
class polynomialbaseline:
    r"""
    Arbitrary-degree polynomial (degree limited to 10, however).

    As a linear baseline is automatically calculated, this polynom is always of
    greater or equal to order 2 (parabolic function).

    .. math::
        f(x) = ampl * \sum_{i=2}^{max} c_i*x^i
    """

    type = "1D"
    args = ["ampl"]
    args.extend([f"c_{i}" for i in range(2, 11)])

    script = """
    MODEL: baseline%(id)d\nshape: polynomialbaseline
    # This polynom starts at the order 2
    # as a linear baseline is additionally fitted automatically
    # parameters must be in the form c_i where i is an integer as shown below
    $ ampl: %(scale).3g, 0.0, None
    $ c_2: 1.0, None, None
    * c_3: 0.0, None, None
    * c_4: 0.0, None, None
    # etc...
    """

    @make_units_compatibility
    def f(self, x, ampl, *c_, **kwargs):
        c = [0.0, 0.0]
        c.extend(c_)
        return ampl * np.polyval(
            np.array(tuple(c))[::-1], _axis_offsets(x, x[x.size // 2])
        )


# #===============================================================================
# # Gaussian2DModel
# #===============================================================================
# class gaussian2dmodel(object):
#    r"""
#    Two dimensional Gaussian model (*not* normalized - peak value is 1).
#
#    .. math::
#        A e^{\frac{-(x-\iso_x)^2}{2 \gb_x^2}} e^{\frac{-(y-\iso_y)^2}{2 \gb_y^2}}
#
#    """
#    args = ['amp','gbx','gby','posx','posy']
#    def f(self, xy, amp, gbx, gby, posx, posy, **kargs):
#        gbx = float(gbx)
#        gby = float(gby)
#        x,y = xy
#        xo = x-posx
#        xdenom = 2*gbx*gbx
#        yo = y-posy
#        ydenom = 2*gby*gby
#        return amp*np.exp(-xo*xo/xdenom-yo*yo/ydenom)
# ======================================================================================
# ======================================================================================
# GaussianModel
# ======================================================================================
class gaussianmodel:
    r"""
    1D Gaussian function.

    When *normalized* is ``True`` (default) the function returns a normalized
    profile whose integral is approximately *ampl*:

    .. math::
        f(x) = \frac{ampl}{\sqrt{2 \pi \sigma^2} } \exp({\frac{-(x-pos)^2}{2 \sigma^2}})

    where :math:`\sigma = \frac{width}{2.3548}` .

    When *normalized* is ``False`` the peak height is exactly *ampl* and the
    normalization factor is omitted.
    """

    type = "1D"
    args = ["ampl", "pos", "width"]

    script = """
    MODEL: line%(id)d\nshape: gaussianmodel
    $ ampl: %(ampl).3f, 0.0, None
    $ width: %(width).3f, 0.0, None
    $ pos: %(pos).3f, %(poslb).3f, %(poshb).3f
    """

    @make_units_compatibility
    def f(self, x, ampl, pos, width, **kwargs):
        gb = width / _GAUSSIAN_WIDTH_PER_SIGMA
        tsq = (x - pos) * 2**-0.5 / gb
        normalized = kwargs.get("normalized", True)
        if normalized:
            w = np.exp(-tsq * tsq) * (2 * np.pi) ** -0.5 / gb
            w = w * _profile_step(x, kwargs)
        else:
            w = np.exp(-tsq * tsq)
        return ampl * w


# ======================================================================================
# LorentzianModel
# ======================================================================================
class lorentzianmodel:
    r"""
    A standard Lorentzian function (also known as the Cauchy distribution).

    When *normalized* is ``True`` (default) the function returns a normalized
    profile whose integral is approximately *ampl*:

    .. math::
        f(x) = \frac{ampl * \lambda}{\pi [(x-pos)^2+ \lambda^2]}

    where :math:`\lambda = \frac{width}{2}` .

    When *normalized* is ``False`` the peak height is exactly *ampl* and the
    normalization factor is omitted.
    """

    type = "1D"
    args = ["ampl", "pos", "width"]

    script = """
    MODEL: line%(id)d\nshape: lorentzianmodel
    $ ampl: %(ampl).3f, 0.0, None
    $ width: %(width).3f, 0.0, None
    $ pos: %(pos).3f, %(poslb).3f, %(poshb).3f
    """

    @make_units_compatibility
    def f(self, x, ampl, pos, width, **kargs):
        lb = width / 2.0
        w = lb / np.pi / (x * x - 2 * x * pos + pos * pos + lb * lb)
        normalized = kargs.get("normalized", True)
        w = w * _profile_step(x, kargs) if normalized else w * np.pi * lb
        return ampl * w


# ======================================================================================
# PseudoVoigtModel
# ======================================================================================
class pseudovoigtmodel:
    """
    A pseudo-Voigt model.

    The pseudo-Voigt profile is a linear combination of Lorentzian and
    Gaussian profiles with the same centre and FWHM:

    .. math::
        f(x) = (1 - ratio) L(x) + ratio G(x)

    The convention follows the existing Voigt parameterization:
    ``ratio=0`` is pure Lorentzian and ``ratio=1`` is pure Gaussian.
    """

    type = "1D"
    args = ["ampl", "pos", "width", "ratio"]

    script = """
    MODEL: line%(id)d\nshape: pseudovoigtmodel
    $ ampl: %(ampl).3f, 0.0, None
    $ width: %(width).3f, 0.0, None
    $ pos: %(pos).3f, %(poslb).3f, %(poshb).3f
    $ ratio: 0.5, 0.0, 1.0
    """

    @make_units_compatibility
    def f(self, x, ampl, pos, width, ratio, **kargs):
        gaussian_part = gaussianmodel().f(x, 1.0, pos, width, **kargs)
        lorentzian_part = lorentzianmodel().f(x, 1.0, pos, width, **kargs)
        return ampl * ((1.0 - ratio) * lorentzian_part + ratio * gaussian_part)


# ======================================================================================
# VoigtModel
# ======================================================================================
class voigtmodel:
    """
    A Voigt model constructed as the convolution of a :class:`GaussianModel` and a :class:`LorentzianModel` .

    Commonly used for spectral line fitting.
    """

    type = "1D"
    args = ["ampl", "pos", "width", "ratio"]

    script = """
    MODEL: line%(id)d\nshape: voigtmodel
    $ ampl: %(ampl).3f, 0.0, None
    $ width: %(width).3f, 0.0, None
    $ pos: %(pos).3f, %(poslb).3f, %(poshb).3f
    $ ratio: 0.1, 0.0, 1.0
    """

    # @make_units_compatibility
    # def f(self, x, ampl, pos, width, ratio, **kargs):
    #     from scipy.special import wofz
    #
    #     gb = ratio * width / 2.3548
    #     lb = (1.0 - ratio) * width / 2.0
    #     if ratio < 1.0e-16:
    #         return lorentzianmodel().f(x, ampl, pos, lb * 2.0, **kargs)
    #     else:
    #         w = wofz(((x - pos) + 1.0j * lb) * 2 ** -0.5 / gb)
    #         w = w.real * (2.0 * np.pi) ** -0.5 / gb
    #         w = w * abs(x[1] - x[0])
    #         return ampl * w

    @staticmethod
    def f(x, ampl, pos, width, ratio, **kargs):
        return asymmetricvoigtmodel().f(x, ampl, pos, width, ratio, asym=0.0, **kargs)


# ======================================================================================
# Asymmetric Voigt Model
# ======================================================================================
class asymmetricvoigtmodel:
    """
    An asymmetric Voigt model.

    A. L. Stancik and E. B. Brauns, Vibrational Spectroscopy, 2008, 47, 66-69.

    When *normalized* is ``True`` (default) the function returns a normalized
    profile whose integral is approximately *ampl*. When *normalized* is
    ``False`` the peak height is exactly *ampl* and the normalization factor
    is omitted.
    """

    type = "1D"
    args = ["ampl", "pos", "width", "ratio", "asym"]

    script = """
        MODEL: line%(id)d\nshape: asymmetricvoigtmodel
        $ ampl: %(ampl).3f, 0.0, None
        $ width: %(width).3f, 0.0, None
        $ pos: %(pos).3f, %(poslb).3f, %(poshb).3f
        $ ratio: 0.1, 0.0, 1.0
        $ asym: 0.1, 0.0, 1.0
        """

    @make_units_compatibility
    def f(self, x, ampl, pos, width, ratio, asym, **kargs):
        from scipy.special import wofz

        g = width
        if asym != 0.0:
            # sigmoid variation of the width
            g = 2.0 * sigmoidmodel().f(x, width, pos, asym)
        gb = ratio * g / 2.3548
        lb = (1.0 - ratio) * g / 2.0
        if ratio < 1.0e-16:
            return lorentzianmodel().f(x, ampl, pos, lb * 2.0, **kargs)
        w = wofz(((x - pos) + 1.0j * lb) * 2**-0.5 / gb)
        w = w.real * (2.0 * np.pi) ** -0.5 / gb
        normalized = kargs.get("normalized", True)
        if normalized:
            w = w * _profile_step(x, kargs)
        else:
            peak = np.max(w)
            if peak > 0:
                w = w / peak
        return ampl * w


# ======================================================================================
# Sigmoid Model
# ======================================================================================


class sigmoidmodel:
    r"""
    A Sigmoid function.

    .. math::
        f(x) = \frac{1.}{1 + \exp(\lambda (x-pos))}
    """

    type = "1D"
    args = ["ampl", "pos", "asym"]

    script = """
    MODEL: line%(id)d\nshape: sigmoidmodel
    $ ampl: %(ampl).3f, 0.0, None
    $ pos: %(pos).3f, %(poslb).3f, %(poshb).3f
    $ asym: %(asym).3f, 0.0, None
    """

    @make_units_compatibility
    def f(self, x, ampl, pos, asym, **kargs):
        w = 1.0 / (1.0 + np.exp(asym * (x - pos) / ampl))
        return ampl * w


# ======================================================================================
# User defined model
# ======================================================================================
class usermodel:
    """Base class for user defined models."""

    type = "1D"
    args = []

    @staticmethod
    def f():
        raise NotImplementedError("This is a base class for user defined models")
