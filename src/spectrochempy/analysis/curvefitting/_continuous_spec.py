"""
Private lowering of explicitly continuous numerical model declarations.

This entry accepts an existing canonical declaration object, never script text.
Calling it explicitly selects continuous profile semantics; it neither detects a
new dialect nor changes Optimize's historical script parser or _from_model_spec.
Each label becomes the prefix label_; COMMON names remain raw. References
address full prefixed inputs or owned quantities and COMMON names, with the
canonical Python expression graph, not historical flat-name aliases or textual
substitution. Duplicate prefixes and collisions with owned/input names are
refused by the existing model contract. Public script markers, versions, parsing, rendering, loading,
units, asymmetric shapes and automatic options remain outside this qualification.
The explicit linear component uses slope*x + intercept on absolute coordinates;
it does not reinterpret polynomialbaseline or Optimize autobase.
Pseudo-Voigt uses a Gaussian area fraction and exact common FWHM; Voigt has
independent convolution sigma/gamma (including fixed/linked pure limits), no
mixture ratio or total FWHM. Owned center-density function contexts come from
the existing factories and remain isolated by component prefix.
"""

from copy import deepcopy
from dataclasses import dataclass

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_model
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting.elementary_models import ConstantModel
from spectrochempy.analysis.curvefitting.elementary_models import PolynomialModel
from spectrochempy.analysis.curvefitting.elementary_models import SigmoidModel
from spectrochempy.analysis.curvefitting.model import LinearModel
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter
from spectrochempy.analysis.curvefitting.model import Parameters
from spectrochempy.analysis.curvefitting.model import _prepare_public_model


@dataclass(frozen=True)
class _ContinuousSpecDraft:
    _source: _FitModelSpec
    _model: Model
    _params: Parameters

    @property
    def source(self):
        return deepcopy(self._source)

    @property
    def model(self):
        return deepcopy(self._model)

    @property
    def params(self):
        return self._params.copy()


def _declaration(name, spec):
    if not isinstance(spec, _ParamSpec) or spec.name != name:
        raise ValueError("Continuous declarations require matching parameter names")
    return Parameter(
        _scalar(spec.value, 1.0),
        min=None if spec.bounds[0] is None else _scalar(spec.bounds[0], 1.0),
        max=None if spec.bounds[1] is None else _scalar(spec.bounds[1], 1.0),
        vary=spec.vary,
        expr=spec.reference,
    )


def _lower_continuous_profiles(source):
    """Copy explicit continuous declarations into the existing Python model graph."""
    if not isinstance(source, _FitModelSpec):
        raise TypeError("Continuous lowering requires a canonical declaration object")
    source = deepcopy(source)
    if (
        not source.components
        or source.expvars
        or source.expnumber != 1
        or source.constraints is not None
    ):
        raise ValueError(
            "Continuous lowering requires scalar 1D declarations without constraints"
        )
    model, inputs = None, {}
    for component in source.components:
        if not component.label:
            raise ValueError(
                "Continuous profiles require explicit unique component labels"
            )
        prefix = component.label + "_"
        if component.model_name == "constantmodel":
            if set(component.params) != {"level"}:
                raise ValueError(
                    "Continuous constant declarations require explicit level"
                )
            part = ConstantModel(prefix=prefix)
        elif component.model_name == "sigmoidmodel":
            if set(component.params) != {"step", "center", "width"}:
                raise ValueError(
                    "Continuous sigmoid declarations require step, center and width"
                )
            part = SigmoidModel(prefix=prefix)
        elif component.model_name == "polynomialmodel":
            degree = component.params.get("degree")
            if (
                degree is None
                or degree.vary
                or degree.reference is not None
                or degree.bounds != (None, None)
            ):
                raise ValueError(
                    "Polynomial degree requires a fixed declaration without bounds or links"
                )
            number = _scalar(degree.value, 1.0)
            if not number.is_integer() or not 0 <= number <= 10:
                raise ValueError(
                    "Polynomial degree must be an integer from 0 through 10"
                )
            expected = {
                "degree",
                "origin",
                "axis_scale",
                *(f"c{i}" for i in range(int(number) + 1)),
            }
            if set(component.params) != expected:
                raise ValueError(
                    "Polynomial declarations require fixed degree/origin/axis_scale and every c0..cN"
                )
            part = PolynomialModel(
                int(number),
                origin=component.params["origin"].value,
                axis_scale=component.params["axis_scale"].value,
                prefix=prefix,
            )
        elif component.model_name == "linearmodel":
            if set(component.params) != {"slope", "intercept"}:
                raise ValueError(
                    "Continuous linear declarations require explicit slope and intercept"
                )
            part = LinearModel(prefix=prefix)
        else:
            families = {
                "gaussianmodel": "gaussian",
                "lorentzianmodel": "lorentzian",
                "pseudovoigtmodel": "pseudovoigt",
                "voigtmodel": "voigt",
            }
            if component.model_name not in families:
                raise ValueError(
                    "Continuous lowering requires a supported public Model shape"
                )
            family = families[component.model_name]
            intensities = set(component.params) & {"height", "area"}
            widths = (
                set(component.params)
                & {
                    "gaussian": {"sigma", "fwhm"},
                    "lorentzian": {"gamma", "fwhm"},
                    "pseudovoigt": {"fwhm"},
                    "voigt": {"sigma", "gamma"},
                }[family]
            )
            extras = {"gaussian_fraction"} if family == "pseudovoigt" else set()
            if (
                len(intensities) != 1
                or len(widths) != (2 if family == "voigt" else 1)
                or set(component.params) != {"center", *intensities, *widths, *extras}
            ):
                raise ValueError(
                    "Continuous profiles require center, exclusive intensity and complete width/fraction groups"
                )
            part = (
                _voigt_model(
                    next(iter(intensities)),
                    prefix=prefix,
                    axis_unit=None,
                    signal_unit=None,
                )
                if family == "voigt"
                else _continuous_peak_model(
                    family,
                    intensity=next(iter(intensities)),
                    width=next(iter(widths)),
                    prefix=prefix,
                )
            )
        model = part if model is None else model + part
        for name, parameter in component.params.items():
            inputs[prefix + name] = _declaration(name, parameter)
    if set(source.common_params) & set(model._names()):
        raise ValueError("COMMON names collide with profile inputs or owned quantities")
    params = model.make_params(**inputs)
    for name, parameter in source.common_params.items():
        params[name] = _declaration(name, parameter)
    model, params, _, _, _ = _prepare_public_model(model, params)
    return _ContinuousSpecDraft(source, model, params)
