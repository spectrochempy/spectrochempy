"""
Private continuous-function boundary; published helpers remain unchanged.

This prototype reuses the model kernels without constructing an estimator.
Intensity and width values are explicit and mutually exclusive. Bare magnitudes
use the declared axis/signal units in typed mode; quantities are converted on
copies. Unknown units are not dimensionless and affine units are excluded.

As in the historical helper boundary, a 1D dataset supplies its sole coordinate
when present, otherwise its data are abscissae. Dataset masks are retained;
masked coordinates must still be finite because the whole grid is evaluated.
Coord/dataset inputs return a new dataset with copied abscissae and masks.
Fallback abscissae are stored directly in a non-rounding coordinate, bypassing
Coord's approximate linearization as well as display rounding.
Numerical vectors return arrays, or quantities when explicit units are supplied.
No public signature, transition policy or continuous DSL dialect is activated.
"""

from copy import deepcopy

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._continuous_profiles import _ContinuousPeak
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


def _evaluate_peak(family, x, center, intensities, widths, axis_unit, signal_unit):
    selected_intensity = [
        (name, value) for name, value in intensities if value is not None
    ]
    selected_width = [(name, value) for name, value in widths if value is not None]
    if len(selected_intensity) != 1 or len(selected_width) != 1:
        raise ValueError("Supply exactly one intensity and exactly one width value")
    intensity, value = selected_intensity[0]
    width, size = selected_width[0]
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
    magnitude = _magnitude(
        value,
        None if signal is None else signal * axis if intensity == "area" else signal,
    )
    result = _ContinuousPeak(family, intensity, width)(
        values, magnitude, _magnitude(center, axis), _magnitude(size, axis)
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
