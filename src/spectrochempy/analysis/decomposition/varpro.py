# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Hard models fitted by variable projection."""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import traitlets as tr

from spectrochempy.analysis._base._analysisbase import DecompositionAnalysis
from spectrochempy.analysis._base._analysisbase import NotFittedError
from spectrochempy.analysis._base._result import FitResult
from spectrochempy.analysis.curvefitting._coordinate_declarations import (
    _prepare_callback_coordinates,
)
from spectrochempy.analysis.curvefitting._optimize_model import _parameter_layout
from spectrochempy.analysis.curvefitting._variable_projection import _SOLVER_OPTIONS
from spectrochempy.analysis.curvefitting._variable_projection import _fit_separable
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import ur
from spectrochempy.utils.decorators import signature_has_configurable_traits

__all__ = ["VarPro"]
__configurables__ = ["VarPro"]


@signature_has_configurable_traits
class VarPro(DecompositionAnalysis):
    r"""
    Fit a hard model of the profiles by variable projection.

    The data are modeled as :math:`X \approx C \cdot S^T`. A model function
    gives the profiles :math:`C` (for example concentrations from a kinetic
    scheme) from a few parameters. For each trial set of parameters, the
    spectra :math:`S^T` are the linear least-squares solution, so the solver
    adjusts the parameters alone. The fit minimizes
    the sum of squared residuals of :math:`X` itself, unlike the model step of
    hard-soft `MCRALS`, which fits the model to the current concentration
    profiles. The spectra are signed: the current implementation applies no
    constraint to them.

    Parameters
    ----------
    model : callable
        ``model(coord, **parameters)`` returns the profiles :math:`C` on the
        observation grid: an array or an `NDDataset` with one row per
        observation of ``X`` and one column per component. ``coord`` is the
        coordinate of the first dimension of ``X`` (for example time), restricted
        to the rows kept for the fit. For an array input, or an `NDDataset`
        without such a coordinate, it is a dimensionless index coordinate that
        gives the original row numbers. The order of the columns sets the order of the
        components, and the number of columns must not change during the fit.
        If the profiles are an `NDDataset`, their units become the units of
        `C`, and labels of their second coordinate name the components.
    parameters : mapping
        Initial values of the model parameters, as for
        ``Optimize(model=callable)``. Each entry is a number or a mapping with
        ``value`` and optional ``bounds``, ``fixed``, ``unit`` and a positive
        ``scale``. The model receives magnitudes in the declared units.
    parameter_coordinates : mapping, optional
        Solver coordinates of the free parameters, as for ``Optimize``. Each
        declaration accepts ``coordinate_transform`` (``'lin'`` or ``'log'``),
        ``log_reference`` and ``normalization_scale``. Logarithmic coordinates
        suit rate constants that span orders of magnitude.
    solver_options : mapping, optional
        ``ftol``, ``xtol``, ``gtol``, ``diff_step`` or ``x_scale`` for the
        bounded trust-region solver (`scipy.optimize.least_squares` with
        ``method='trf'``). Other options, such as a robust loss, are refused:
        they would change the objective of the solver but not that of the
        least-squares spectra. With ``parameter_coordinates``, ``x_scale`` is
        refused because the coordinates set the normalization.
    log_level : str, int or None, optional, default: None
        An explicit level changes the global logging level. If None, preserve
        the current level set by ``scp.set_loglevel()``.
    warm_start : bool, optional, default: False
        Start a new fit from the parameters of the previous fit instead of the
        declared initial values.

    See Also
    --------
    MCRALS : Multivariate curve resolution, including hard-soft models.
    Optimize : Fit a model to data, including full-grid callable models.
    ActionMassKinetics : Concentration profiles of a reaction scheme.

    Notes
    -----
    Only the observations retained in ``X`` enter the fit: masked entries and
    non-finite values are left out. Fully masked rows and columns are removed
    before ``model`` is called and restored as masked in the outputs. Other
    masked entries are treated as missing values (NaN). Each
    channel gets the spectra that best fit its retained observations; a
    channel without retained observation gets NaN spectra.

    Some spectra are not unique. A channel with fewer retained observations
    than components gets one exact solution, with zeros for the components it
    cannot resolve; ``result.diagnostics['support_limited_channels']`` counts
    these channels. If the profiles are linearly dependent, for example with a
    constant column added to a closed scheme,
    ``result.diagnostics['linear_rank_deficient']`` is True and the spectra of
    the redundant components are set to zero. In both cases, the fitted data
    are unique but the split between components is not.

    `St` carries units; the inherited `components` holds the same values
    without units.

    The solver can stop before convergence, for example when ``max_fun_calls``
    is reached, without a warning: check ``result.diagnostics['status']`` and
    ``['message']`` before comparing fits.

    The fit is local: it starts from the declared values and stops at a local
    minimum. Different starts can reach different minima, and some models have
    several parameter sets with the same fit (for example exchanged rate
    constants in ``A -> B -> C`` with unconstrained spectra). A large
    ``result.diagnostics['jacobian_condition']`` flags parameters that the data
    do not determine separately. A small value does not exclude them: the
    Jacobian is a finite difference of the profiles, and integration errors
    can hide them. This happens at the default accuracy of numerically
    integrated profiles, and still at ``rtol=1e-8``. Use ``rtol=1e-10`` and
    ``atol=1e-12`` or tighter before reading it, compare it only between fits
    with the same settings, and confirm with refits from other starts.

    The parameter covariance is not computed yet:
    ``result.diagnostics['covariance_reason']`` states why.

    Examples
    --------
    >>> time = scp.Coord.linspace(0.0, 30.0, 61, title="time", units="min")
    >>> kinetics = scp.ActionMassKinetics(
    ...     ("A -> B", "B -> C"), {"A": 1.0, "B": 0.0, "C": 0.0}, [0.4, 0.08]
    ... )
    >>> spectra = scp.NDDataset([[1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [0.0, 0.2, 1.0]])
    >>> X = scp.dot(kinetics.integrate(time), spectra)
    >>> def profiles(t, k1, k2):
    ...     scheme = scp.ActionMassKinetics(
    ...         ("A -> B", "B -> C"), {"A": 1.0, "B": 0.0, "C": 0.0}, [k1, k2]
    ...     )
    ...     return scheme.integrate(t)
    >>> fit = scp.VarPro(
    ...     profiles, {"k1": {"value": 0.3, "bounds": (0, 5)}, "k2": 0.05}
    ... ).fit(X)
    >>> sorted(round(value, 3) for value in fit.fitted_parameters.values())
    [0.08, 0.4]
    """

    max_fun_calls = tr.Integer(
        default_value=None,
        allow_none=True,
        help=(
            "Maximum number of residual evaluations of the solver, counted as "
            "SciPy's ``nfev``. None keeps the SciPy default."
        ),
    ).tag(config=True)

    def __init__(
        self,
        model,
        parameters,
        *,
        parameter_coordinates=None,
        solver_options=None,
        log_level=None,
        warm_start=False,
        **kwargs,
    ):
        if not callable(model):
            raise TypeError("model must be callable")
        if not isinstance(parameters, Mapping) or not parameters:
            raise ValueError("parameters must be a nonempty mapping")
        parameters = deepcopy(dict(parameters))
        _parameter_layout(deepcopy(parameters))
        solver_options = deepcopy(dict(solver_options or {}))
        if solver_options.keys() - _SOLVER_OPTIONS:
            raise ValueError(
                "Unsupported VarPro solver options: "
                f"{sorted(solver_options.keys() - _SOLVER_OPTIONS)}"
            )
        if parameter_coordinates is not None:
            if "x_scale" in solver_options:
                raise ValueError(
                    "Explicit coordinates own x_scale; use their normalization"
                )
            parameter_coordinates = deepcopy(dict(parameter_coordinates))
            _prepare_callback_coordinates(deepcopy(parameters), parameter_coordinates)
        super().__init__(log_level=log_level, warm_start=warm_start, **kwargs)
        self._model = model
        self._parameters = parameters
        self._parameter_coordinates = parameter_coordinates
        self._solver_options = solver_options
        self._separable = None
        self._profile_units = None
        self._component_labels = None

    def fit(self, X, Y=None):
        """
        Fit the model profiles and the spectra to ``X``.

        Parameters
        ----------
        X : `NDDataset` or :term:`array-like` of shape (:term:`n_observations`, :term:`n_features`)
            Real-valued observations, one row per point of the profile coordinate (for
            example time) and one column per channel. Masked entries that do
            not cover a whole row or column are treated as missing values and
            appear as NaN in ``X`` after the fit.
        Y : None
            Ignored.

        Returns
        -------
        self
            The fitted instance itself.
        """
        return super().fit(self._prepare_input(X), Y)

    def transform(self, X=None, **kwargs):
        """
        Return the fitted model profiles.

        The profiles are those of the last fit. ``X`` is validated like the
        input of `fit` and must have the shape of the fitted data, but it
        changes neither the profiles nor the data stored by the fit.

        Parameters
        ----------
        X : `NDDataset` or :term:`array-like`, optional
            Data with the shape of the fitted data. If not provided, the
            data of the last fit is used.
        **kwargs : keyword parameters, optional
            See Other Parameters.

        Returns
        -------
        `NDDataset`
            Dataset of shape (:term:`n_observations`, :term:`n_components`),
            with the units of the profiles returned by ``model``, as `C`.

        Other Parameters
        ----------------
        n_components : `int`, optional, default: `None`
            The number of leading profiles to return. If `None`, all the
            profiles are returned.
        """
        if not self._fitted:
            raise NotFittedError()
        if X is not None:
            X = self._prepare_input(X)
            if tuple(np.shape(X)) != tuple(self._X_shape):
                raise ValueError(
                    "VarPro.transform returns the fitted profiles: X must have "
                    "the shape of the fitted data"
                )
        profiles = super().transform(None, **kwargs)
        profiles.units = self._profile_units
        return profiles

    @staticmethod
    def _prepare_input(X):
        if np.ma.isMaskedArray(X):
            X = NDDataset(X)
        data = X.data if isinstance(X, NDDataset) else np.asarray(X)
        if np.iscomplexobj(data):
            raise TypeError("VarPro requires real-valued data")
        if np.ndim(data) != 2:
            raise ValueError(
                "VarPro requires 2-D data: one row per observation and one "
                "column per channel"
            )
        if not isinstance(X, NDDataset) or not X.is_masked:
            return X
        mask = np.broadcast_to(np.asarray(X.mask, dtype=bool), X.shape)
        whole = mask.all(axis=1, keepdims=True) | mask.all(axis=0, keepdims=True)
        partial = mask & ~whole
        if not partial.any():
            return X
        X = X.copy()
        values = np.array(X.data, dtype=float)
        values[partial] = np.nan
        X.data = values
        X.remove_masks()
        X.mask = mask & whole
        return X

    def _start_parameters(self):
        parameters = deepcopy(self._parameters)
        if self._warm_start and self._separable is not None:
            for name, value in self._separable.parameters.items():
                spec = parameters[name]
                if isinstance(spec, Mapping):
                    parameters[name] = {**spec, "value": value}
                else:
                    parameters[name] = value
        return parameters

    def _profile_coordinate(self):
        dim = self._X.dims[0]
        coord = self._X.coord(dim)
        if coord is None or coord.data is None:
            index = np.arange(self._X_shape[0], dtype=float)
            mask = np.broadcast_to(np.asarray(self._X_mask, dtype=bool), self._X_shape)
            if mask.any():
                index = index[~mask.all(axis=-1)]
            return Coord(index, title="index")
        if hasattr(coord, "default"):
            coord = coord.default
        return coord.copy()

    def _fit(self, X, Y=None):
        X = np.asarray(X, dtype=float)
        n_rows = X.shape[0]
        valid = np.isfinite(X)
        coord = self._profile_coordinate()
        self._profile_units, self._component_labels = None, None

        def profiles(**values):
            result = self._model(coord.copy(), **values)
            if isinstance(result, NDDataset):
                if result.ndim != 2 or result.shape[0] != n_rows:
                    raise ValueError(
                        "The model must return one row per retained observation "
                        "and one column per component"
                    )
                self._profile_units = result.units
                labels = None
                if result.coord(result.dims[1]) is not None:
                    labels = result.coord(result.dims[1]).labels
                if labels is not None and np.ndim(labels) == 1:
                    self._component_labels = [str(label) for label in labels]
                result = np.asarray(result.data)
            return result

        fit = _fit_separable(
            profiles,
            X,
            self._start_parameters(),
            valid=valid,
            parameter_coordinates=None
            if self._parameter_coordinates is None
            else _prepare_callback_coordinates(
                self._start_parameters(), self._parameter_coordinates
            ),
            max_calls=self.max_fun_calls,
            options=self._solver_options,
        )
        self._separable = fit
        self._n_components = int(fit.concentrations.shape[1])
        self._components = fit.spectra
        return fit.concentrations, fit.spectra

    def _transform(self, X=None):
        return self._outfit[0]

    def _inverse_transform(self, X_transform):
        X_transform = np.asarray(X_transform, dtype=float)
        if X_transform.ndim == 1:
            X_transform = X_transform.reshape(-1, 1)
        return np.dot(X_transform, self._components[: X_transform.shape[1]])

    def _get_components(self):
        return self._components

    def _get_component_labels(self, n):
        if self._component_labels is not None and len(self._component_labels) == n:
            return list(self._component_labels)
        return super()._get_component_labels(n)

    def _require_fit(self):
        if not self._fitted or self._separable is None:
            raise NotFittedError(
                message="The fit method must be used before accessing the VarPro outputs"
            )
        return self._separable

    def _with_role(self, dataset, role_id, units):
        dataset = self._apply_analysis_output_metadata(
            dataset,
            role_id=role_id,
            meta_from="_X",
            direct_x=None,
            direct_y=None,
            direct_x_kind="none",
            direct_y_kind="none",
        )
        dataset.units = units
        return dataset

    def _spectra_units(self):
        x_units = getattr(self._X, "units", None)
        c_units = self._profile_units
        if x_units is None and c_units is None:
            return None
        return (x_units or ur.dimensionless) / (c_units or ur.dimensionless)

    @property
    def C(self):
        """
        Fitted profiles, with one row per observation and one column per component.

        The observation axis carries the first coordinate of ``X``. The units
        are those of the profiles returned by ``model``, if any.
        """
        self._require_fit()
        return self._with_role(
            self.transform(), "concentration_profiles", self._profile_units
        )

    @property
    def St(self):
        """
        Fitted signed spectra, with one row per component and one column per channel.

        Their units are those of ``X`` divided by those of `C`.
        """
        self._require_fit()
        return self._with_role(
            self.components, "spectral_profiles", self._spectra_units()
        )

    @property
    def fitted_parameters(self):
        """Fitted values of all model parameters, in their declared units."""
        return dict(self._require_fit().parameters)

    @property
    def result(self):
        """
        `FitResult` of the last fit.

        ``outputs`` holds ``fitted_parameters``, ``parameter_names`` (the
        free parameters), ``C``, ``St`` and ``residuals``. ``diagnostics``
        holds the counts of observations and parameters, the degrees of
        freedom, ``rss``, ``lack_of_fit`` (relative to the norm of the retained
        observations), the linear rank, the condition number of the Kaufman
        Jacobian with unit-norm columns (``jacobian_condition``, infinite for
        a zero column, None without free parameter or when
        ``jacobian_status`` is ``"rank_change"``), the active bounds and
        the solver status. ``covariance_reason`` explains why no covariance is
        reported.
        """
        fit = self._require_fit()
        residuals = self._with_role(
            self.X - self.inverse_transform(),
            "residuals",
            getattr(self._X, "units", None),
        )
        diagnostics = dict(fit.diagnostics)
        diagnostics["covariance_reason"] = "not_implemented"
        return FitResult(
            estimator="VarPro",
            parameters={
                "parameters": deepcopy(self._parameters),
                "parameter_coordinates": deepcopy(self._parameter_coordinates),
                "solver_options": deepcopy(self._solver_options),
                "max_fun_calls": self.max_fun_calls,
                "warm_start": self._warm_start,
            },
            outputs={
                "fitted_parameters": dict(fit.parameters),
                "parameter_names": tuple(fit.free_names),
                "C": self.C,
                "St": self.St,
                "residuals": residuals,
            },
            diagnostics=diagnostics,
        )
