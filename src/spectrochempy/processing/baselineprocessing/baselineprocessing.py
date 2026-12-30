# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Module implementing the `Baseline` class for baseline corrections and related methods."""

import inspect

import numpy as np
import scipy.interpolate
import scipy.signal
import traitlets as tr
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

from spectrochempy.analysis._base._analysisbase import AnalysisConfigurable
from spectrochempy.analysis._base._analysisbase import AnalysisSourceMetadata
from spectrochempy.application.application import info_
from spectrochempy.application.application import warning_
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.processing.baselineprocessing._distribution import (
    _distribution_baseline,
)
from spectrochempy.processing.baselineprocessing._whittaker import _whittaker_baseline
from spectrochempy.processing.baselineprocessing.baselineutils import lls
from spectrochempy.processing.baselineprocessing.baselineutils import lls_inv
from spectrochempy.utils.constants import TYPE_FLOAT
from spectrochempy.utils.constants import TYPE_INTEGER
from spectrochempy.utils.coordrange import trim_ranges
from spectrochempy.utils.decorators import _wrap_ndarray_output_to_nddataset
from spectrochempy.utils.decorators import signature_has_configurable_traits
from spectrochempy.utils.decorators import transfer_source_context
from spectrochempy.utils.exceptions import NotFittedError
from spectrochempy.utils.traits import NDDatasetType

__all__ = [
    "Baseline",
    "get_baseline",
    "basc",
    "detrend",
    "asls",
    "snip",
    "rubberband",
    "lls",
    "lls_inv",
]
__configurables__ = ["Baseline"]
__dataset_methods__ = ["get_baseline", "basc", "detrend", "asls", "snip", "rubberband"]

_common_see_also = """
See Also
--------
Baseline : Manual baseline correction processor.
get_baseline : Compute a baseline using the `Baseline` class.
basc : Make a baseline correction using the `Baseline` class.
asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
rubberband : Perform a Rubberband baseline correction.
autosub: Perform an automatic subtraction of reference.
detrend : Remove a polynomial trend along the last dimension of a dataset.
"""


# ======================================================================================
# Baseline class processor
# ======================================================================================
@signature_has_configurable_traits
# Note: with this decorator
# Configurable traits are added to the signature as keywords
# if they are not yet present.
class Baseline(AnalysisConfigurable):
    """
    Baseline Correction processor.

    The baseline correction can be applied to 1D datasets consisting in a single row
    with :term:`n_features` or to a 2D dataset with shape (:term:`n_observations`,
    :term:`n_features`).

    When dealing with 2D datasets, the baseline correction can be applied either
    sequentially (default) or using a multivariate approach (parameter
    `multivariate` set to `True`).

    - The ``'sequential'`` approach which can be used for both 1D and 2D datasets
      consists in fitting the baseline sequentially for each observation row (spectrum).

    - The ``'multivariate'`` approach can only be applied to 2D datasets (at least 3
      observations).
      The 2D dataset is first dimensionally reduced into several principal
      components using a conventional Singular Value Decomposition :term:`SVD` or a
      non-negative matrix factorization (:term:`NMF`).
      Each component is then fitted before an inverse transform performed to recover
      the baseline correction.

    In both approaches, various models can be used to estimate the
    baseline.

    - ``'detrend'`` : remove trends from data. Depending on the ``order`` parameter,
      the detrend can be `constant` (mean removal), `linear` (order=1), `quadratic` (order=2)
      or `cubic` (order=3).
    - ``'asls'`` : Asymmetric Least Squares Smoothing baseline correction. This method
      is based on the work of Eilers and Boelens (:cite:`eilers:2005`).
    - ``'arpls'`` : Asymmetrically reweighted penalized least squares.
    - ``'aspls'`` : Adaptive smoothness penalized least squares, with an
      ``aspls_asymmetry`` coefficient of 0.5 by default (the pybaselines variant).
      These two models require finite real unmasked 1D or rowwise 2D data on a
      regular grid with at least three points. Multivariate fitting, LLS and
      breakpoints are not supported. ``lamb`` penalizes second differences in
      sample indices, not physical distances. Broad or negative peaks may be
      absorbed into the baseline; these models are not automatic selectors.
      A ``RuntimeWarning`` reports an unsuccessful weight convergence test.
    - ``'snip'`` : Simple Non-Iterative Peak (SNIP) detection algorithm
      (:cite:`ryan:1988`).
    - ``'distribution'`` : Experimental automatic signal/noise classification,
      segment interpolation and mean smoothing (:cite:t:`wang:2013`,
      Supporting Information S5-S7). The half-width
      ``distribution_width`` is in sample points, not coordinate units. Only
      finite real unmasked 1D or row-wise 2D data on a regular grid are supported;
      multivariate, LLS and breakpoints are unsupported. Broad weak peaks can
      be mistaken for baseline and removed. Inspect ``baseline`` and peak areas;
      this model is not a general replacement for manual support regions.
      Uses locally averaged endpoints (the published Y/R formula is ambiguous),
      population SD and positive noise estimates; no diffusion-edited/resampling
      extension. NumPy/SciPy implementation without an NMR package dependency.
    - ``'rubberband'`` : Rubberband baseline correction.
    - ``'polynomial'`` : Fit a nth-degree polynomial to the data. The order of
      the polynomial is defined by the ``order`` parameter. The baseline is then
      obtained by evaluating the polynomial at each feature defined in predefined
      `ranges` parameter.

    By default, `ranges` is set to the feature limits (i.e., ``ranges=[features[0],
    features[-1]]``) and the baseline is fitted on the full range of the dataset.

    For the ``'polynomial'`` model, the default ``include_limits=True`` adds a few
    points at each end of the spectrum to the given `ranges`: set
    ``include_limits=False`` to fit only on the given ranges (the ranges actually
    used are given by `used_ranges`). Float range limits are coordinate values.
    Integer limits are first compared with the coordinate domain as coordinate
    values (e.g., ``ranges=[[10, 20]]`` on a 1000 to 4000 cm⁻¹ axis raises an
    error), and integer ranges that intersect this domain are then used as
    indices when the data are selected. Integers are therefore not a reliable
    way to give indices: use floats for coordinates, e.g. ``[1100.0, 1200.0]``
    rather than ``[1100, 1200]``.

    The last axis of the input dataset must have finite coordinates that are
    strictly increasing or strictly decreasing. Irregularly spaced coordinates
    are accepted by the other models as long as they are strictly monotonic.
    The experimental distribution model requires a regular grid. Duplicated coordinate
    values, direction changes, and non-finite values (``NaN`` or infinities)
    are rejected with a ``ValueError`` when ``fit`` is called.

    Parameters
    ----------
    log_level : str, int or None, optional, default: None
        An explicit level changes the global logging level. If None, preserve
        the current level set by ``scp.set_loglevel()``.
    warm_start : `bool`, optional, default: `False`
        When fitting repeatedly on the same dataset, but for multiple
        parameter values (such as to find the value maximizing performance),
        reuse the solution of the previous call to fit and add more components
        (if available) in a sequential manner.

        When `warm_start` is `True`, the existing fitted model attributes is used to
        initialize the new model in a subsequent call to `fit`.

    See Also
    --------
    fit : Fit a baseline model on a X dataset.
    transform : Transform the input dataset X using the current model.
    corrected : Dataset with baseline removed.
    get_baseline : Compute a baseline using the Baseline class processor.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    """

    #     if not ranges and dataset.meta.regions is not None:
    #         # use the range stored in metadata
    #         ranges = dataset.meta.regions["baseline"]

    # ----------------------------------------------------------------------------------
    # Configuration parameters
    # ----------------------------------------------------------------------------------
    multivariate = tr.Union(
        (tr.Bool(), tr.CaselessStrEnum(["nmf", "svd"])),
        default_value=False,
        help="For 2D datasets, if `True` or if multivariate='svd' or 'nmf' , a "
        "multivariate method is used to fit a "
        "baseline on the principal components determined using a SVD decomposition "
        " if `multivariate='svd'` or `True`, or a NMF factorization if "
        "`multivariate='nmf'`,"
        "followed by an inverse-transform to retrieve the baseline corrected "
        "dataset. If `False`, a sequential method is used which consists in fitting a "
        "baseline on each row (observations) of the dataset.",
    ).tag(config=True)

    model = tr.CaselessStrEnum(
        [
            "polynomial",
            "detrend",
            "asls",
            "arpls",
            "aspls",
            "snip",
            "rubberband",
            "distribution",
        ],
        default_value="polynomial",
        help="""The model used to determine the baseline.

* `polynomial`: the baseline correction is determined by a nth-degree polynomial fitted
  on the data belonging to the selected `ranges`. The `order` parameter to determine the
  degree of the polynomial.
* `detrend`: removes a constant, linear or polynomial trend to the data. The order of
  the trend is determined by the `order` parameter.
* `asls`: the baseline is determined by an asymmetric least square algorithm.
* `arpls`: reweighted penalized least squares on a regular, unmasked grid.
* `aspls`: adaptive smoothness penalized least squares on a regular, unmasked grid.
* `snip`: the baseline is determined by a simple non-iterative peak detection
  algorithm.
* `rubberband`: the baseline is determined by a rubberband algorithm.
* `distribution`: experimental distribution classification; see class notes and
  ``distribution_width``. Broad weak signals can be removed as baseline.
""",
    ).tag(config=True)

    distribution_width = tr.Int(
        default_value=20,
        help="Half-width in samples of the experimental distribution model's "
        "centered noise windows (up to 2*width+1 points). Broad weak peaks can "
        "be removed as baseline; inspect the fitted baseline and peak areas.",
    ).tag(config=True, min=1)

    lls = tr.Bool(
        default_value=False,
        help="If `True`, the baseline is determined on data transformed using the "
        "log-log-square transform. This compress the dynamic range of signal and thus "
        "emphasize smaller features. This parameter is always `True` for the 'snip' "
        "model.",
    ).tag(config=True)

    aspls_asymmetry = tr.Float(
        default_value=0.5,
        help="Positive logistic weighting coefficient for asPLS. The default 0.5 "
        "follows pybaselines; the published coefficient is 2.",
    ).tag(config=True)

    order = tr.Union(
        (
            tr.Integer(),
            tr.CaselessStrEnum(["constant", "linear", "quadratic", "cubic", "pchip"]),
        ),
        default_value=1,
        help="""Polynom order to use for polynomial/pchip interpolation or detrend.

* If an integer is provided, it is the order of the polynom to fit, i.e. 1 for linear,
* If a string if provided among  `constant`, `linear`, `quadratic` and `cubic`,
  it is equivalent to order O (`constant`) to 3 (`cubic`).
* If a string equal to `pchip` is provided, the polynomial interpolation is replaced
  by a piecewise cubic hermite interpolation
  (see `scipy.interpolate.PchipInterpolator`)""",
    ).tag(config=True, min=1)

    lamb = tr.Float(
        default_value=1e5,
        help="The smoothness parameter for AsLS, arPLS and asPLS. Larger values make the "
        "baseline stiffer. Values should be in the range (0, 1e9).",
    ).tag(config=True)

    asymmetry = tr.Float(
        default_value=0.05,
        help="The asymmetry parameter for the AsLS method. "
        "It is typically between 0.001 "
        "and 0.1. 0.001 gives almost the same fit as the unconstrained least squares",
    ).tag(config=True, min=0.001)

    snip_width = tr.Integer(
        help="The width of the window used to determine the baseline using the SNIP "
        "algorithm.",
    ).tag(config=True, min=0)

    tol = tr.Float(
        default_value=1e-3,
        help="Tolerance for AsLS, arPLS and asPLS. The latter two use relative "
        "weight changes. Smaller values make the "
        "fitting better but potentially increases the number of iterations and the "
        "running time. Values should be in the range (0, 1).",
    ).tag(config=True, min=0, max=1)

    max_iter = tr.Integer(50, help="Maximum iterations for AsLS, arPLS and asPLS.").tag(
        config=True,
        min=1,
    )
    n_components = tr.Integer(
        default_value=5,
        help="Number of components to use for the multivariate method "
        "(:term:`n_observations` >= `n_components`).",
    ).tag(config=True, min=1)

    ranges = tr.List(
        tr.Union((tr.List(minlen=2, maxlen=2), tr.Float())),
        default_value=[],
        help="A sequence of features values or feature's regions which are assumed to "
        "belong to the baseline. Feature ranges are defined as a list of 2 "
        "numerical values (start, end). Single values are internally converted to "
        "a pair (start=value, end=start). The limits of the spectra are "
        "automatically added during the fit process unless the `include_limits` "
        "parameter is `False`.",
    ).tag(config=True)

    include_limits = tr.Bool(
        default_value=True,
        help="Whether to automatically include the features limits "
        "to the specified ranges.",
    ).tag(config=True)

    breakpoints = tr.List(
        default_value=[],
        help="""Breakpoints to define piecewise segments of the data,
specified as a vector containing coordinate values or indices indicating the location
of the breakpoints. Breakpoints are useful when you want to compute separate
baseline/trends for different segments of the data.
""",
    )
    # ----------------------------------------------------------------------------------
    # Runtime parameters
    # ----------------------------------------------------------------------------------
    _X_ranges = NDDatasetType(
        help="The dataset containing only the sections corresponding to _ranges",
    )
    _ranges = tr.List(help="The actual list of ranges after trim and clean-up")

    # ----------------------------------------------------------------------------------
    # Initialisation
    # ----------------------------------------------------------------------------------
    def __init__(
        self,
        log_level=None,
        warm_start=False,
        **kwargs,
    ):
        # call the super class for initialisation of the configuration parameters
        # to do before anything else!
        super().__init__(
            log_level=log_level,
            warm_start=warm_start,
            **kwargs,
        )

    # ----------------------------------------------------------------------------------
    # Private methods
    # ----------------------------------------------------------------------------------
    def _validate_reweighted_input(self, X):
        label = f"{self.model} baseline"
        if self.multivariate or self.lls or self.breakpoints:
            raise ValueError(
                f"{label} does not support multivariate, lls or breakpoints"
            )
        if not isinstance(X, NDDataset):
            raise ValueError(f"{label} requires a dataset with regular coordinates")
        data = np.asarray(X.data)
        if (
            data.ndim not in (1, 2)
            or data.shape[-1] < 3
            or data.size == 0
            or data.dtype.kind not in "fiu"
            or not np.isfinite(data).all()
        ):
            raise ValueError(
                f"{label} requires finite real 1D or 2D data, at least 3 points"
            )
        if np.any(X.mask):
            raise ValueError(f"{label} does not support masked input")
        try:
            coordinate = X.coordset[X.dims[-1]]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"{label} requires regularly spaced coordinates") from exc
        if coordinate.data is None or not coordinate.linear:
            raise ValueError(f"{label} requires regularly spaced coordinates")
        if not np.isfinite(self.lamb) or self.lamb <= 0:
            raise ValueError(f"{label} requires finite lamb > 0")
        if not np.isfinite(self.tol) or not 0 < self.tol < 1:
            raise ValueError(f"{label} requires finite 0 < tol < 1")
        if isinstance(self.max_iter, bool) or self.max_iter < 1:
            raise ValueError(f"{label} requires max_iter >= 1")
        if self.model == "aspls" and (
            not np.isfinite(self.aspls_asymmetry) or self.aspls_asymmetry <= 0
        ):
            raise ValueError(f"{label} requires finite aspls_asymmetry > 0")

    @tr.validate("distribution_width")
    def _validate_distribution_width(self, proposal):
        value = proposal.value
        if isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError("distribution_width must be a positive integer")
        return value

    def _validate_distribution_input(self, X):
        if self.multivariate or self.lls or self.breakpoints:
            raise ValueError(
                "distribution baseline does not support multivariate, lls or breakpoints"
            )
        if not isinstance(X, NDDataset):
            raise ValueError(
                "distribution baseline requires a dataset with regular coordinates"
            )
        data = np.asarray(X.data)
        if (
            data.ndim not in (1, 2)
            or data.size == 0
            or data.dtype.kind not in "fiu"
            or not np.isfinite(data).all()
        ):
            raise ValueError("distribution baseline requires finite real 1D or 2D data")
        if np.any(X.mask):
            raise ValueError("distribution baseline does not support masked input")
        try:
            coordinate = X.coordset[X.dims[-1]]
        except (AttributeError, TypeError, KeyError) as exc:
            raise ValueError(
                "distribution baseline requires regular coordinates"
            ) from exc
        if (
            coordinate.data is None
            or not np.isfinite(coordinate.data).all()
            or (coordinate.size > 2 and not coordinate.linear)
        ):
            raise ValueError(
                "distribution baseline requires regularly spaced coordinates"
            )

    @tr.validate("breakpoints")
    def _validate_breakpoints(self, proposal):
        if proposal.value is None:
            return []
        return sorted(proposal.value)

    @tr.validate("n_components")
    def _validate_n_components(self, proposal):
        # n_components cannot be higher than the number of observations
        npc = proposal.value
        if self._X_is_missing:
            return npc
        return max(1, min(npc, self._X.shape[0]))

    @tr.validate("order")
    def _validate_order(self, proposal):
        # order provided as string must be transformed to int
        order = proposal.value
        if isinstance(order, str) and order != "pchip":
            order = {"constant": 0, "linear": 1, "quadratic": 2, "cubic": 3}[
                order.lower()
            ]
        return order

    @tr.validate("ranges")
    def _validate_ranges(self, proposal):
        # ranges must be transformed using trim_range
        ranges = proposal.value

        if isinstance(ranges, tuple) and len(ranges) == 1:
            ranges = ranges[0]  # probably passed with no start to the compute function
        if not isinstance(ranges, list | tuple):
            ranges = list(ranges)

        if (
            len(ranges) == 2
            and isinstance(ranges[0], TYPE_INTEGER + TYPE_FLOAT)
            and isinstance(ranges[1], TYPE_INTEGER + TYPE_FLOAT)
        ):
            # a pair a values, we interpret this as a single range
            ranges = [[ranges[0], ranges[1]]]

        # prepare the final ranges : find the single values
        for i, item in enumerate(ranges[:]):
            if isinstance(item, TYPE_INTEGER + TYPE_FLOAT):
                # a single numerical value: interpret this as a single range
                item = [item, item]
            ranges[i] = item

        # clean the result (reorder and suppress overlaps)
        return trim_ranges(*ranges)

    @staticmethod
    def _coordinate_domain_bounds(values):
        values = np.asarray(values)
        if values.size == 0:
            raise ValueError(
                "Baseline polynomial fitting requires a non-empty coordinate domain."
            )
        return min(values[0], values[-1]), max(values[0], values[-1])

    @staticmethod
    def _range_intersects_domain(range_pair, domain_min, domain_max):
        return not (range_pair[1] < domain_min or range_pair[0] > domain_max)

    @staticmethod
    def _format_domain(domain_min, domain_max):
        return f"[{domain_min}, {domain_max}]"

    @staticmethod
    def _last_axis_is_monotone_nondecreasing(dataset):
        """
        Return whether the dataset last axis is already fully monotone nondecreasing.

        This is a local fast-path guard for ``Baseline.fit()``: when the relevant
        axis is already in the exact order required by the historical ascending
        sort path, we can skip the corresponding ``sort(inplace=True,
        descend=False)`` call without changing results.
        """
        values = np.asarray(dataset.coordset[dataset.dims[-1]].data)
        if values.size < 2:
            return True
        return bool(np.all(values[:-1] <= values[1:]))

    def _ensure_last_axis_monotone_nondecreasing(self, dataset):
        if self._last_axis_is_monotone_nondecreasing(dataset):
            return False
        dataset.sort(inplace=True, descend=False)
        return True

    @staticmethod
    def _validate_last_axis_coordinates(X):
        """
        Reject invalid last-axis coordinates before any fitting work.

        The last axis coordinates must be finite and strictly increasing or
        strictly decreasing (full-axis check, not inferred from the axis
        endpoints). Duplicated coordinate values and direction changes are
        rejected, as well as ``NaN`` or infinite values. Irregularly spaced
        but strictly monotonic coordinates are accepted.
        """
        try:
            coord = X.coordset[X.dims[-1]]
            values = np.asarray(coord.data)
        except (AttributeError, TypeError):
            # inputs without usable coordinates (plain arrays or datasets
            # without a coordset) are left to the existing machinery, which
            # reports its own historical error; anything else must propagate
            return
        if values.dtype.kind not in "fiu" or values.size < 2:
            return
        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Baseline fitting requires finite last-axis coordinates: "
                "NaN or infinite coordinate values are not accepted."
            )
        diffs = np.diff(values)
        if not (np.all(diffs > 0) or np.all(diffs < 0)):
            raise ValueError(
                "Baseline fitting requires last-axis coordinates to be "
                "strictly increasing or strictly decreasing: duplicated "
                "coordinate values and direction changes are not accepted."
            )

    def _polynomial_edge_ranges(self, values):
        values = np.asarray(values)
        if values.size == 0:
            raise ValueError(
                "Baseline polynomial fitting requires a non-empty coordinate domain."
            )
        required = self._minimum_polynomial_support_points()
        span = min(values.size, max(3, int(np.ceil(required / 2))))
        return [[values[0], values[span - 1]], [values[-span], values[-1]]]

    def _minimum_polynomial_support_points(self):
        if self.order == "pchip":
            return 2
        return int(self.order) + 1

    def _validate_requested_polynomial_ranges(self, ranges, domain_min, domain_max):
        if not ranges:
            return

        invalid_ranges = [
            pair
            for pair in ranges
            if not self._range_intersects_domain(pair, domain_min, domain_max)
        ]
        if not invalid_ranges:
            return

        domain = self._format_domain(domain_min, domain_max)
        hint = ""
        if any(
            isinstance(limit, int | np.integer) and not isinstance(limit, bool)
            for pair in invalid_ranges
            for limit in pair
        ):
            hint = (
                " Integer range limits are interpreted as indices and float "
                "limits as coordinates when points are selected, but this check "
                "compares all limits with the coordinate values: give "
                "coordinates as floats."
            )
        if len(invalid_ranges) == len(ranges):
            raise ValueError(
                "Requested baseline ranges do not intersect the coordinate "
                f"domain {domain}. Requested ranges={ranges}.{hint}"
            )

        raise ValueError(
            "Some requested baseline ranges do not intersect the coordinate "
            f"domain {domain}. Non-intersecting ranges={invalid_ranges}.{hint}"
        )

    def _validate_polynomial_support(self, x_support, dataset_coord):
        support_values = np.asarray(x_support)
        distinct_support = np.unique(support_values).size
        required = self._minimum_polynomial_support_points()
        domain_min, domain_max = self._coordinate_domain_bounds(dataset_coord.data)
        domain = self._format_domain(domain_min, domain_max)

        if distinct_support == 0:
            raise ValueError(
                "Baseline polynomial support is empty after range selection. "
                f"Coordinate domain={domain}, used_ranges={self._ranges}."
            )

        if distinct_support >= required:
            return

        distinct_dataset = np.unique(np.asarray(dataset_coord.data)).size
        if distinct_dataset < required and distinct_support == distinct_dataset:
            raise ValueError(
                "Dataset is too short for the requested baseline polynomial fit: "
                f"order={self.order!r}, distinct_points={distinct_dataset}, "
                f"required_points>={required}, coordinate domain={domain}."
            )

        raise ValueError(
            "Baseline polynomial support is too small for the requested fit: "
            f"order={self.order!r}, distinct_support_points={distinct_support}, "
            f"required_points>={required}, coordinate domain={domain}, "
            f"used_ranges={self._ranges}."
        )

    def _assemble_polynomial_support_dataset(self, X, ranges):
        dim = X.dims[-1]
        section_data = []
        section_coordsets = []
        empty_ranges = []

        for pair in ranges:
            keys = X._make_index((Ellipsis, slice(*pair)))
            data = X.masked_data[keys]
            if data.shape[-1] == 0:
                empty_ranges.append(pair)
                continue
            section_data.append(data)
            section_coordsets.append(X.coordset._slice_dims(X.dims, keys))

        if not section_data:
            return None, empty_ranges

        concatenated = np.ma.concatenate(tuple(section_data), axis=-1)

        out = X.copy(deep=False)
        out._data = np.asarray(concatenated)
        out._mask = concatenated.mask
        out._coordset = X.coordset._concatenate_dim(dim, section_coordsets)
        return out, empty_ranges

    @tr.observe("_X", "ranges", "include_limits", "model", "multivariate")
    def _preprocess_as_X_or_ranges_changed(self, change):
        # set X and ranges using the new or current value
        X = None
        if change.name == "_X":
            X = change.new
        elif self._fitted:
            X = self._X

        if not self._fitted and X is None:
            # nothing to do
            return

        if self.model not in [
            "polynomial",
        ]:
            # such as detrend, or asls we work on the full data so range is the
            # full feature range.
            self._X_ranges = X.copy()
            return

        requested_ranges = change.new if change.name == "ranges" else self.ranges.copy()
        ranges = requested_ranges.copy()
        if X is None:
            # not a lot to do here
            # just return after cleaning ranges
            self._ranges = ranges = trim_ranges(*ranges)
            return

        lastcoord = X.coordset[X.dims[-1]]
        x = lastcoord.data
        domain_min, domain_max = self._coordinate_domain_bounds(x)
        self._validate_requested_polynomial_ranges(
            requested_ranges, domain_min, domain_max
        )

        if self.include_limits and X is not None:
            # be sure to extend ranges with the extrema of the x-axis
            # (it will not make a difference if this was already done before)
            # we have to take into account the possibility of transposed data,
            # so we can't use directly X.x
            ranges += self._polynomial_edge_ranges(x)

        if self.breakpoints:
            # we should also include breakpoints in the ranges
            inc = lastcoord.spacing
            inc = inc.m if hasattr(inc, "magnitude") else inc
            ranges += [[bp - inc, bp + inc] for bp in self.breakpoints]

        # trim, order and clean up ranges (save it in self._ranges)
        self._ranges = ranges = trim_ranges(*ranges)

        if not ranges:
            raise ValueError(
                "No baseline support ranges were selected for polynomial fitting. "
                "Provide at least one range or keep include_limits=True."
            )

        # Extract the dataset sections corresponding to the provided ranges.
        # This preserves the existing location-slicing semantics while avoiding
        # the construction of intermediate NDDataset sections that would
        # immediately be re-concatenated for polynomial fitting.
        X_ranges, empty_ranges = self._assemble_polynomial_support_dataset(X, ranges)

        hint = (
            "Integer range limits are interpreted as indices and float limits "
            "as coordinates."
        )
        if X_ranges is None:
            domain = self._format_domain(domain_min, domain_max)
            raise ValueError(
                "No baseline support points could be selected from the requested "
                f"ranges. Coordinate domain={domain}, used_ranges={ranges}. {hint}"
            )
        if empty_ranges:
            warning_(
                f"Baseline ranges {empty_ranges} select no points and are "
                f"ignored. {hint}"
            )

        self._X_ranges = X_ranges

        # we will also do necessary validation of other parameters:
        if self.multivariate:
            self.n_components = self.n_components  # fire the validation

    @staticmethod
    def _coerce_fit_float64(values, label):
        """Convert fitting inputs to float64 and reject finite overflow."""
        arr = np.asarray(values)
        if arr.dtype.type is np.float64:
            return arr
        with np.errstate(over="ignore", under="ignore"):
            converted = arr.astype(np.float64, copy=True)
        if np.any(np.isfinite(arr) & ~np.isfinite(converted)):
            raise ValueError(f"Baseline {label} exceeds the double-precision range")
        return converted

    def _fit(self, xbase, ybase, Xpart):
        # core _fit method:
        # calculate the baseline according to the current approach and model

        # get the last coordinate of the dataset
        lastcoord = Xpart.coordset[Xpart.dims[-1]]
        x = self._coerce_fit_float64(lastcoord.data, "coordinate")
        xbase = self._coerce_fit_float64(xbase, "coordinate")
        ybase = self._coerce_fit_float64(ybase, "input")

        # get the number of observations and features
        M, N = Xpart.shape if Xpart.ndim == 2 else (1, Xpart.shape[0])

        # eventually transform the compress y data dynamic using log-log-square
        # operator. lls requires positive data.
        if self.model == "snip":
            self.lls = True
        offset_lls = ybase.min() if self.lls else 0
        Y = ybase if not self.lls else lls(ybase - offset_lls)

        # when using `nmf` multivariate factorization, it works much better when data
        # start at zero so we will remove the minimum value of the data and restore it
        # after the fit
        offset_nmf = Y.min() if self.multivariate == "nmf" else 0
        Y = Y - offset_nmf

        # Initialization varies according to the approach used (multivariate or not)
        # ---------------------------------------------------------------------------
        if not self.multivariate:
            # sequential method
            _store = np.zeros((M, N))
        else:
            M = self.n_components
            _store = np.zeros((M, N))
            if self.multivariate == "nmf":
                # mutivariate NMF factorization
                from sklearn.decomposition import NMF

                nmf = NMF(n_components=M, init="random", random_state=0)
                T = nmf.fit_transform(Y)
                Y = nmf.components_
            else:
                # multivariate SVD method
                U, s, Vt = np.linalg.svd(Y, full_matrices=False, compute_uv=True)
                T = U[:, 0:M] @ np.diag(s)[0:M, 0:M]
                Y = Vt[0:M]

        # -----------------------------------------
        # Polynomial interpolation, detrend
        # -----------------------------------------
        if self.model in ["polynomial", "detrend"] and self.order != "pchip":
            # polynomial interpolation or detrend process
            # using parameter `order` and predetermined ranges
            polycoef = np.polynomial.polynomial.polyfit(
                xbase,
                Y.T,
                deg=self.order,
                rcond=None,
                full=False,
            )
            _store = np.polynomial.polynomial.polyval(x, polycoef)

        # -------------------------------------------------------------------------
        # PChip interpolation (piecewise cubic hermite interpolation) using ranges
        # -------------------------------------------------------------------------
        elif self.model == "polynomial" and self.order == "pchip":
            # pchip interpolation
            for i in range(M):
                interp = scipy.interpolate.PchipInterpolator(xbase, Y[i])
                _store[i] = interp(x)

        # -----------------------------------------------------
        # Simple Non-Iterative Peak (SNIP) detection algorithm
        # -----------------------------------------------------
        # based on :cite:`Ryan1988` ,
        # and  https://stackoverflow.com/questions/57350711/
        # baseline-correction-for-spectroscopic-data
        elif self.model == "snip":
            # SNIP baseline correction

            # First phase: transform the data Y -> LLS(Y - offset)
            # This has been done already, so proceed to the next phase

            # Second phase: multipass peak clipping loop
            # on the scanned window
            for w in range(self.snip_width - 8):
                mean = (np.roll(Y, -w, axis=1) + np.roll(Y, w, axis=1)) / 2
                Y[:, w : N - w] = np.minimum(Y[:, w : N - w], mean[:, w : N - w])

            # Third phase: reduce progressively the snip_width for the last passes by a
            # factor sqrt(2) (cf. ryan:1988)
            f = np.sqrt(2)
            for w in range(self.snip_width - 8, self.snip_width):
                w = int(np.ceil(w / f))  # decrease the window size by factor f
                mean = (np.roll(Y, -w, axis=1) + np.roll(Y, w, axis=1)) / 2
                Y[:, w : N - w] = np.minimum(Y[:, w : N - w], mean[:, w : N - w])
                f = f * np.sqrt(2)  # in next iteration the window size will
                # be decreased by another factor sqrt(2)

            # Last phase: do an inverse transform Y = LLS^-1(G) + offset
            # will be done later
            _store = Y[:, ::-1] if self._X.coord(1).is_descendant else Y

        # ------------------------
        # AsLS baseline correction
        # ------------------------
        # see
        # https://stackoverflow.com/questions/29156532/python-baseline-correction-library
        elif self.model == "asls":
            # AsLS fitted baseline
            # For now, this doesn't work with masked data
            lamb = self.lamb
            p = self.asymmetry
            D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(N, N - 2))

            for i in range(M):
                w = np.ones(N)
                w_old = 1e5
                y = Y[i].squeeze()
                # make the data positive (to allow the use of NNMF instead of SVD)
                mi = y.min()
                y -= mi
                iter = 0
                while True:
                    W = sparse.spdiags(w, 0, N, N)
                    C = W + lamb * D.dot(D.transpose())
                    # Convert once to a direct-solver-friendly sparse format to
                    # avoid gallery-facing SparseEfficiencyWarning noise.
                    z = spsolve(C.tocsc(), w * y)
                    w = p * (y > z) + (1 - p) * (y < z)
                    change = np.sum(np.abs(w_old - w)) / N
                    # info_(change)
                    if change <= self.tol:
                        info_(f"Convergence reached in {iter} iterations")
                        break
                    if iter >= self.max_iter:
                        info_(f"Maximum number of iterations {self.max_iter} reached")
                        break
                    w_old = w
                    iter += 1
                # do not forget to add to mi to get the original data back
                z += mi
                _store[i] = z[::-1] if self._X.x.is_descendant else z

        elif self.model in {"arpls", "aspls"}:
            for i in range(M):
                fitted, converged = _whittaker_baseline(
                    Y[i],
                    self.model,
                    self.lamb,
                    self.tol,
                    self.max_iter,
                    self.aspls_asymmetry,
                )
                if not converged:
                    warning_(
                        f"{self.model} baseline row {i}: weight convergence was not "
                        "reached; inspect the baseline and adjust lamb, tol or max_iter.",
                        RuntimeWarning,
                    )
                _store[i] = fitted

        elif self.model == "distribution":
            for i in range(M):
                fitted = _distribution_baseline(Y[i], self.distribution_width)
                _store[i] = fitted[::-1] if lastcoord.is_descendant else fitted

        elif self.model == "rubberband":
            # Rubberband baseline correction
            # (do not work with multivariate approach)
            # based on a solution found here:
            # https://dsp.stackexchange.com/questions/2725/how-to-perform-a-rubberband-correction-on-spectroscopic-data
            x = np.arange(N)
            for i in range(M):
                y = Y[i].squeeze()
                # Find the convex hull
                v = ConvexHull(np.array(np.column_stack((x, y)))).vertices
                # Array v contains indices of the vertex points,
                # arranged in the counterclockwise direction,
                # e.g. [892, 125, 93, 0, 4, 89, 701, 1023].
                # We have to extract part where v is ascending, e.g. 0–1023.
                # Rotate convex hull vertices until they start from the lowest one
                v = np.roll(v, -v.argmin())
                # Leave only the ascending part
                v = v[: v.argmax() + 1]
                # Create baseline using linear interpolation between vertices
                _store[i] = np.interp(x, x[v], y[v])

        # inverse transform to get the baseline in the original data space
        # this depends on the approach used (multivariate or not)
        baseline = T @ _store if self.multivariate else _store

        # eventually inverse lls transform
        if self.lls:
            baseline = lls_inv(baseline) + offset_lls

        # eventually add the offset for nmf
        if self.multivariate == "nmf":
            baseline += offset_nmf

        # unsqueeze data (needed to restore masks properly)
        if baseline.ndim == 1:
            baseline = baseline[np.newaxis]

        # now return the baseline
        return baseline

    # ----------------------------------------------------------------------------------
    # Public methods/properties
    # ----------------------------------------------------------------------------------
    def fit(self, X):
        """
        Fit a baseline model on a `X` dataset.

        Parameters
        ----------
        X : `NDDataset` or :term:`array-like` of shape (:term:`n_observations`, :term:`n_features`)
            Training data. The last-axis coordinates must be finite and
            strictly increasing or strictly decreasing (duplicated values,
            direction changes and non-finite values are rejected).

        Returns
        -------
        self
            The fitted instance itself.

        Raises
        ------
        ValueError
            If the last-axis coordinates are not finite, or not strictly
            increasing or strictly decreasing.

        """
        # Reset the fitted state first: a rejected fit must not leave the
        # instance exposing results from a previous successful fit.
        self._fitted = False
        self._source_context = None
        self._reweighted_fit_parameters = None

        # Reject invalid last-axis coordinates before any copy, range
        # construction, mask removal, sort or numerical work.
        self._validate_last_axis_coordinates(X)
        if self.model == "distribution":
            self._validate_distribution_input(X)
        if self.model in {"arpls", "aspls"}:
            self._validate_reweighted_input(X)

        self._fitted = False  # reinit this flag

        # Set X
        # -----
        X = X.copy()
        self._X_input_was_1d = X.ndim == 1

        # Capture the scientific source context before the ``_X`` trait
        # coercion (``NDDatasetType.validate`` rebuilds the dataset through
        # ``NDDataset(value)`` and re-defaults ``description`` and ``author``).
        # Each fit replaces the snapshot so no context can leak between two
        # fits of the same instance.
        self._source_context = (
            AnalysisSourceMetadata(X) if isinstance(X, NDDataset) else None
        )

        if (
            self.model == "asls"
        ):  # AsLS doesn't work for now with masked data (see _fit)
            # so we will remove the mask and restore it after the fit
            self.Xmasked = X.copy()
            X.remove_masks()

        # fire the X and _ranges validation and preprocessing.
        self._X = X

        # get the last axis coordinates
        Xx = self._X.coordset[self._X.dims[-1]]

        # _X_ranges has been computed when X and _ranges were set,
        # but we need increasing order of the coordinates
        self._ensure_last_axis_monotone_nondecreasing(self._X_ranges)

        # to simplify further operation we also sort the self._X data
        descend = Xx.is_descendant
        self._ensure_last_axis_monotone_nondecreasing(self._X)
        Xx = self._X.coordset[self._X.dims[-1]]  # get it again after sorting

        # _X_ranges is now ready, we can fit. _Xranges contains
        # only the baseline data to fit
        ybase = self._X_ranges.data  # baseline data
        lastcoord = self._X_ranges.coordset[self._X_ranges.dims[-1]]
        xbase = lastcoord.data  # baseline x-axis

        # Handling breakpoints
        # --------------------
        # include the extrema of the x-axis as breakpoints
        bplist = [Xx.data[0], Xx.data[-1]]
        # breakpoints can be provided as indices or as values.
        # we convert them to values
        for bp in self.breakpoints:
            bp = Xx.data[bp] if not isinstance(bp, TYPE_FLOAT) else bp
            bplist.append(bp)
        # sort and remove duplicates
        bplist = sorted(set(bplist))
        if len(bplist) == 1:
            bplist = [bplist[0], bplist[0]]

        # loop on breakpoints pairs
        baseline = np.zeros(
            self._X.shape,
            dtype=np.result_type(self._X.data.dtype, np.float64),
        )
        istart = lastcoord.loc2index(bplist[0])
        ixstart = Xx.loc2index(bplist[0])
        for end in bplist[1:]:
            iend = lastcoord.loc2index(end)
            ixend = Xx.loc2index(end)
            # fit the baseline on each segment
            xb = xbase[istart : iend + 1]
            yb = ybase[..., istart : iend + 1]
            Xpart = self._X[..., ixstart : ixend + 1]
            if self.model == "polynomial":
                self._validate_polynomial_support(xb, Xx)
            baseline[..., ixstart : ixend + 1] = self._fit(xb, yb, Xpart)
            istart = iend + 1
            ixstart = ixend + 1

        # sort back o the original order
        if descend:
            baseline = baseline[..., ::-1]
            self._X.sort(inplace=True, descend=True)

        if self.model == "asls":  # restore the mask
            baseline = np.ma.array(baseline, mask=self.Xmasked.mask, copy=False)
            self._X._mask = self.Xmasked.mask

        self._outfit = (baseline, bplist)  # store the result
        if self.model in {"arpls", "aspls"}:
            self._reweighted_fit_parameters = self._history_parameters()

        # if the process was successful, _fitted is set to True so that other method
        # which needs fit will be possibly used.
        self._fitted = True
        return self

    @property
    # The estimated baseline output keeps its own (explicitly deferred)
    # metadata policy: the acquisition date is not transferred to it, so its
    # public behavior is unchanged by the single-source context transfer.
    @_wrap_ndarray_output_to_nddataset(include_acquisition_date=False)
    def baseline(self):
        """Computed baseline."""
        if not self._fitted:
            raise NotFittedError
        return self._outfit[0]

    def transform(self):
        """
        Return a dataset with baseline removed.

        Returns
        -------
        NDDataset
            Dataset with baseline correction applied
        """
        if (
            self.model == "asls"
            and hasattr(self, "Xmasked")
            and not getattr(self, "_reweighted_fit_parameters", None)
        ):
            corrected = self.Xmasked - self.baseline
            self._annotate_corrected_history(corrected)
            self._restore_corrected_context(corrected)
            return corrected

        corrected = self.X - self.baseline
        self._annotate_corrected_history(corrected)
        if getattr(self, "_X_input_was_1d", False):
            restored = self.baseline.copy()
            restored._data = np.ma.getdata(corrected.data)[0]
            # The strict-1D rebuild starts from the estimated baseline, so the
            # source context and the operation history of the corrected signal
            # are restored explicitly to match the plain subtraction result.
            self._restore_corrected_context(restored)
            restored._history = list(corrected._history or [])
            return restored

        self._restore_corrected_context(corrected)
        return corrected

    def _restore_corrected_context(self, out):
        """
        Restore the pre-coercion source context onto a corrected output.

        The corrected signal is a single-source output (the estimated baseline
        is derived from the same source), so it receives the source context
        captured at fit time. The estimated baseline output is intentionally
        left untouched (its own policy is decided separately).
        """
        context = getattr(self, "_source_context", None)
        if context is not None:
            transfer_source_context(context, out)
            if getattr(self, "_reweighted_fit_parameters", None):
                out.name = context.name
        return out

    def _history_parameters(self):
        """Return the effective scientific parameters of the fitted baseline."""
        fitted = getattr(self, "_reweighted_fit_parameters", None)
        if fitted is not None:
            return fitted.copy()
        parameters = {"model": self.model}
        if self.model in {"polynomial", "detrend"}:
            parameters["order"] = self.order
        if self.model == "polynomial":
            parameters["ranges"] = self._ranges
            parameters["include_limits"] = self.include_limits
        if self.model == "asls":
            parameters.update(
                lamb=self.lamb,
                asymmetry=self.asymmetry,
                tol=self.tol,
                max_iter=self.max_iter,
            )
        if self.model == "distribution":
            parameters.update(
                distribution_width=self.distribution_width, experimental=True
            )
        if self.model in {"arpls", "aspls"}:
            parameters.update(lamb=self.lamb, tol=self.tol, max_iter=self.max_iter)
            if self.model == "aspls":
                parameters["aspls_asymmetry"] = self.aspls_asymmetry
        if self.model == "snip":
            parameters["width"] = self.snip_width
        if self.breakpoints:
            parameters["breakpoints"] = self.breakpoints
        if self.multivariate:
            parameters["multivariate"] = self.multivariate
            parameters["n_components"] = self.n_components
        return parameters

    def _history_message(self):
        """Return the readable description of the applied baseline correction."""
        fitted = getattr(self, "_reweighted_fit_parameters", None)
        if fitted is not None:
            return f"Corrected baseline using {fitted['model']} model"
        message = f"Corrected baseline using {self.model} model"
        if self.model in {"polynomial", "detrend"}:
            message += f" (order {self.order})"
        if self.multivariate:
            message += f" (multivariate {self.multivariate})"
        return message

    def _annotate_corrected_history(self, corrected):
        """
        Record the baseline method in place of the arithmetic subtraction step.

        The corrected signal is computed by subtracting the fitted baseline, so
        the shared arithmetic machinery appends one ``subtract`` entry first.
        That entry keeps the compact operand descriptions; this method replaces
        it with the scientific operation and its effective parameters so the
        implementation detail does not hide the method that was applied.
        """
        entries = corrected.history_entries
        if not entries or entries[-1]["operation"] != "subtract":
            return corrected

        subtraction = entries[-1]
        parameters = self._history_parameters()
        sources = subtraction["parameters"].get("sources")
        if sources is not None:
            parameters["sources"] = sources
        entries[-1] = {
            "date": subtraction["date"],
            "operation": "baseline_correction",
            "parameters": parameters,
            "message": self._history_message(),
        }
        corrected.replace_history(entries)
        return corrected

    @property
    def corrected(self):
        """Dataset with baseline removed."""
        return self.transform()

    def params(self, default=False):
        """
        Return the current configuration parameters.

        Parameters
        ----------
        default : `bool`, optional, default: `False`
            If True, return the default parameters.

        Returns
        -------
        `MetaConfigurable`
            The current configuration parameters.

        """
        d = super().params(default)
        if not default:
            d.ranges = self._ranges
        return d

    @property
    def used_ranges(self):
        """
        The actual ranges used during fitting.

        Eventually the features limits are included and the list returned is trimmed,
        cleaned and ordered.
        """
        # if not self._fitted:
        #    raise NotFittedError
        return self._ranges

    # ----------------------------------------------------------------------------------
    # Plot methods
    # ----------------------------------------------------------------------------------
    def plot(self, **kwargs):
        r"""
        Plot the original, baseline and corrected dataset.

        Parameters
        ----------
        show_regions : bool, optional
            If True, display the regions used for baseline fitting.
            Default is False.
        **kwargs : keyword arguments, optional
            Options of `~spectrochempy.plot_baseline` (``region_color``,
            ``region_alpha``, ``clear``, ``show``, ``output``, ``linewidth``,
            ``linestyle``, ``baseline_linestyle``, ``baseline_color``).
            ``original``, ``baseline``, ``corrected``, ``regions`` and ``ax``
            are set by the method and cannot be passed. Any other unknown
            keyword argument is ignored and a warning naming the ignored
            arguments is emitted.

        Returns
        -------
        tuple
            (ax_top, ax_bottom) matplotlib axes.

        """
        from spectrochempy.plotting.composite.plotbaseline import _warn_ignored_kwargs
        from spectrochempy.plotting.composite.plotbaseline import plot_baseline

        known = {
            name
            for name, param in inspect.signature(plot_baseline).parameters.items()
            if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
        }
        unknown = [k for k in kwargs if k not in known]
        if unknown:
            _warn_ignored_kwargs(unknown, stacklevel=3, caller="Baseline.plot")
            kwargs = {k: v for k, v in kwargs.items() if k in known}

        original = self.X
        baseline = self.baseline
        corrected = self.corrected

        regions = getattr(self, "_ranges", None)
        show_regions_flag = kwargs.pop("show_regions", False)

        return plot_baseline(
            original=original,
            baseline=baseline,
            corrected=corrected,
            regions=regions,
            show_regions=show_regions_flag,
            **kwargs,
        )


# ======================================================================================
# API / NDDataset functions
# ======================================================================================
# Instead of using directly the Baseline class, we provide here some functions
# which are eventually more user-friendly and which can be used directly on NDDataset or
# called from the API.
_MISSING = object()


def _resolve_baseline_ranges(ranges, kwargs):
    """Resolve positional ranges and the public ``ranges`` keyword alias."""
    keyword_ranges = kwargs.pop("ranges", _MISSING)
    if keyword_ranges is _MISSING:
        return ranges
    if ranges:
        raise TypeError(
            "Baseline ranges must be passed either positionally or with the "
            "'ranges' keyword, not both."
        )
    if isinstance(keyword_ranges, list | tuple):
        return tuple(keyword_ranges)
    return (keyword_ranges,)


def _fitted_baseline(dataset, ranges, kwargs):
    """Return one fitted `Baseline` processor for a public wrapper call."""
    ranges = _resolve_baseline_ranges(ranges, kwargs)
    constructor = {
        key: kwargs.pop(key) for key in ("log_level", "warm_start") if key in kwargs
    }
    blc = Baseline(**constructor)
    # by default, model is 'polynomial' and order is 1.
    # kwargs can overwrite these default values
    configurable = set(blc.traits(config=True)) | {"breakpoints"}
    for key, value in kwargs.items():
        if key not in configurable:
            raise TypeError(f"Unexpected baseline keyword argument {key!r}")
        setattr(blc, key, value)

    # if model is 'polynomial' and no ranges is provided, we use the features limits
    # and order='linear'
    if blc.model == "polynomial":
        if not ranges and blc.order != 1:
            warning_(
                f"As no ranges were provided, baseline() uses the feature limits "
                f"with order='linear'. Provided order={blc.order} is ignored",
            )
            blc.order = "linear"
        blc.ranges = ranges

    blc.fit(dataset)
    return blc


def get_baseline(dataset, *ranges, **kwargs):
    r"""
    Compute a baseline using the Baseline class processor.

    If no ranges is provided, the features limits are used.
    See `Baseline` for detailed information on the parameters.

    Parameters
    ----------
    dataset : a `NDDataset` instance
        The dataset where to calculate the baseline.
    *ranges : a variable number of pair-tuples
        The regions taken into account for the manual baseline correction.
    **kwargs
        Optional keyword parameters (see `Baseline` Parameters for a detailed
        information).

    Returns
    -------
    `NDDataset`
        The computed baseline

    See Also
    --------
    Baseline : Manual baseline correction processor.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    Notes
    -----
    For more flexibility and functionality, it is advised to use the Baseline class
    processor instead.

    Masked input regions are preserved on the returned baseline.

    """
    blc = _fitted_baseline(dataset, ranges, kwargs)
    return blc.baseline


def basc(dataset, *ranges, **kwargs):
    r"""
    Compute a baseline corrected dataset using the Baseline class processor.

    If no ranges is provided, the features limits are used.
    See `Baseline` for detailed information on the parameters.

    Parameters
    ----------
    dataset : a `NDDataset` instance
        The dataset where to correct the baseline.
    *ranges : a variable number of pair-tuples
        The regions taken into account for the manual baseline correction.
    **kwargs
        Optional keyword parameters (see `Baseline` Parameters for more
        detailed information).

    Returns
    -------
    `NDDataset`
        The computed baseline corrected dataset

    See Also
    --------
    Baseline : Manual baseline correction processor.
    get_baseline : Compute a baseline using the Baseline class.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    Notes
    -----
    For more flexibility and functionality, it is advised to use the Baseline class
    processor instead.

    Masked input regions are preserved on the returned corrected dataset.

    """
    blc = _fitted_baseline(dataset, ranges, kwargs)
    corrected = dataset - blc.baseline
    blc._annotate_corrected_history(corrected)
    return corrected


def detrend(dataset, order="linear", breakpoints=None):
    r"""
    Remove a polynomial trend along the last dimension of a dataset.

    Depending on the ``order`` parameter, `detrend` removes the best-fit
    polynomial line (in the least-squares sense) along the last dimension and
    returns the remaining data in a new dataset. The input is not modified.

    Parameters
    ----------
    dataset : `NDDataset`
        The input data.
    order : non-negative `int` or `str` among ['constant', 'linear', 'quadratic', 'cubic'], optional, default:'linear'
        The order of the polynomial trend.

        * If ``order=0`` or ``'constant'``, the mean of the data is subtracted to remove
          a shift trend.
        * If ``order=1`` or ``'linear'`` (default), the best straight-fit line is
          subtracted from data to remove a linear trend (drift).
        * If ``order=2`` or ``order='quadratic'``, the best-fit nth-degree polynomial
          line is subtracted from data to remove a quadratic polynomial trend.
        * ``order=n`` can also be used to remove any nth-degree polynomial trend.

    breakpoints : :term:`array_like`, optional
        Breakpoints to define piecewise segments of the data, specified as a vector
        containing coordinate values or indices indicating the location of the
        breakpoints. Breakpoints are useful when you want to compute separate trends
        for different segments of the data.

    Returns
    -------
    `NDDataset`
        A new dataset detrended along its last dimension. The input dataset is
        unchanged.

    See Also
    --------
    Baseline : Manual baseline correction processor.
    get_baseline : Compute a baseline using the Baseline class.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    """
    if breakpoints is None:
        breakpoints = []

    blc = Baseline()
    blc.model = "detrend"
    blc.order = order
    blc.breakpoints = breakpoints
    blc.fit(dataset)

    return blc.transform()


def asls(dataset, lamb=1e5, asymmetry=0.05, tol=1e-3, max_iter=50):
    r"""
    Asymmetric Least Squares Smoothing baseline correction.

    This method is based on the work of Eilers and Boelens (:cite:`eilers:2005`).

    Parameters
    ----------
    dataset : `NDDataset`
        The input data.
    lamb : `float`, optional, default:1e5
        The smoothness parameter for the AsLS method. Larger values make the
        baseline stiffer. Values should be in the range `(0, 1e9)`.
    asymmetry : `float`, optional, default:0.05
        The asymmetry parameter for the AsLS method. It is typically between 0.001
        and 0.1. 0.001 gives almost the same fit as the unconstrained least squares.
    tol : `float`, optional, default:1e-3
        The tolerance parameter for the AsLS method. Smaller values improve the
        fit but may increase the number of iterations and the runtime. Values
        should be in the range `(0, 1)`.
    max_iter : `int`, optional, default:50
        Maximum number of :term:`AsLS` iterations.

    Returns
    -------
    `NDDataset`
        The baseline corrected dataset.

        Masked input regions are preserved in the returned dataset.

    See Also
    --------
    Baseline : Manual baseline correction processor.
    get_baseline : Compute a baseline using the Baseline class.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    """
    blc = Baseline()
    blc.model = "asls"
    blc.lamb = lamb
    blc.asymmetry = asymmetry
    blc.tol = tol
    blc.max_iter = max_iter
    blc.fit(dataset)

    return blc.transform()


def snip(dataset, snip_width=50):
    """
    Perform the Simple Non-Iterative Peak (SNIP) detection algorithm.

    See :cite:t:`ryan:1988`.

    Parameters
    ----------
    dataset : `NDDataset`
        The input data.
    snip_width : `int`, optional, default:50
        The width of the window used to determine the baseline using the SNIP algorithm.

    Returns
    -------
    `NDDataset`
        The baseline corrected dataset.

        Masked input regions are preserved in the returned dataset.

    See Also
    --------
    Baseline : Manual baseline correction processor.
    get_baseline : Compute a baseline using the Baseline class.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    """
    blc = Baseline()
    blc.model = "snip"
    blc.snip_width = snip_width
    blc.fit(dataset)

    return blc.transform()


def rubberband(dataset):
    """
    Rubberband baseline correction.

    The algorithm is faster than the AsLS method, but it is less controllable as there
    is no parameter to tune.

    Parameters
    ----------
    dataset : `NDDataset`
        The input data.

    Returns
    -------
    `NDDataset`
        The baseline corrected dataset.

        Masked input regions are preserved in the returned dataset.

    See Also
    --------
    Baseline : Manual baseline correction processor.
    get_baseline : Compute a baseline using the Baseline class.
    basc : Make a baseline correction using the Baseline class.
    asls : Perform an Asymmetric Least Squares Smoothing baseline correction.
    snip : Perform a Simple Non-Iterative Peak (SNIP) detection algorithm.
    rubberband : Perform a Rubberband baseline correction.
    autosub: Perform an automatic subtraction of reference.
    detrend : Remove a polynomial trend along the last dimension of a dataset.

    """
    blc = Baseline()
    blc.model = "rubberband"
    blc.fit(dataset)

    return blc.transform()
