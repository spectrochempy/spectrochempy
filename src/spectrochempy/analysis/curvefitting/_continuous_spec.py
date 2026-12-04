"""
Private lowering of explicitly continuous, numerical G/L declarations.

This entry accepts an existing canonical declaration object, never script text.
Calling it explicitly selects continuous profile semantics; it neither detects a
new dialect nor changes Optimize's historical script parser or _from_model_spec.
Each label becomes the prefix label_; COMMON names remain raw. References
address full prefixed inputs or owned quantities and COMMON names, with the
canonical Python expression graph, not historical flat-name aliases or textual
substitution. Duplicate prefixes and collisions with owned/input names are
refused by the existing model contract. Public script markers, versions, parsing, rendering, loading,
units, other shapes and automatic options remain outside this qualification.
"""

from copy import deepcopy
from dataclasses import dataclass

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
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
    """Copy explicit canonical G/L declarations into the existing Python model graph."""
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
        if component.model_name not in ("gaussianmodel", "lorentzianmodel"):
            raise ValueError(
                "Continuous lowering only accepts Gaussian/Lorentzian profiles"
            )
        if not component.label:
            raise ValueError(
                "Continuous profiles require explicit unique component labels"
            )
        family = "gaussian" if component.model_name == "gaussianmodel" else "lorentzian"
        intensities = set(component.params) & {"height", "area"}
        widths = set(component.params) & (
            {"sigma", "fwhm"} if family == "gaussian" else {"gamma", "fwhm"}
        )
        if (
            len(intensities) != 1
            or len(widths) != 1
            or set(component.params) != {"center", *intensities, *widths}
        ):
            raise ValueError(
                "Continuous profiles require center and exclusive intensity/width groups"
            )
        prefix = component.label + "_"
        part = _continuous_peak_model(
            family,
            intensity=next(iter(intensities)),
            width=next(iter(widths)),
            prefix=prefix,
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
