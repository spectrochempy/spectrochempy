# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Implementation of Partial Least Square regression (using scikit-learn library)."""

import numpy as np
import traitlets as tr
from packaging.version import Version
from sklearn import cross_decomposition

from spectrochempy.analysis._base._analysisbase import CrossDecompositionAnalysis
from spectrochempy.analysis._base._analysisbase import _wrap_ndarray_output_to_nddataset
from spectrochempy.analysis._base._result import AnalysisResult
from spectrochempy.application.application import warning_
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.utils.decorators import signature_has_configurable_traits
from spectrochempy.utils.exceptions import NotFittedError

__all__ = ["PLSRegression"]
__configurables__ = ["PLSRegression"]

# get scikitkearn version
from sklearn import __version__ as sklearn_version

if Version(sklearn_version) < Version("1.5"):
    # raise a deprecation warning if the version is less than 1.5 (added in scpy 0.8.2)
    warning_(
        f"Your version of scikit-learn ({sklearn_version}) is < 1.5 and will "
        "soon be deprecated in SpectroChemPy. Please upgrade to at least 1.5."
    )


# ======================================================================================
# class PLSRegression
# ======================================================================================
@signature_has_configurable_traits
class PLSRegression(CrossDecompositionAnalysis):
    _pipeline_contract_managed = True
    _learned_attributes = CrossDecompositionAnalysis._learned_attributes + (
        "_x_weights",
        "_y_weights",
        "_x_loadings",
        "_y_loadings",
        "_x_scores",
        "_y_scores",
        "_x_rotations",
        "_y_rotations",
        "_coef",
        "_intercept",
        "_n_iter",
        "_n_feature_in",
        "_n_components",
        "_fit_masked_feature_columns",
    )

    # ----------------------------------------------------------------------------------
    # Runtime Parameters,
    # only those specific to PLSRegression, the other being defined in AnalysisConfigurable.
    # ----------------------------------------------------------------------------------
    # define here only the variable that you use in fit or transform functions
    _plsregression = tr.Instance(
        cross_decomposition.PLSRegression,
        help="The instance of sklearn.cross_decomposition.PLSRegression used in this model",
    )

    # ----------------------------------------------------------------------------------
    # Configuration parameters
    # ----------------------------------------------------------------------------------

    n_components = tr.Int(
        default_value=2,
        help="Number of components to keep. Should be in the range [1, min(n_samples, "
        "n_features, n_targets)].",
    ).tag(config=True)

    scale = tr.Bool(default_value=True, help="Whether to scale X and Y.").tag(
        config=True,
    )

    max_iter = tr.Int(
        default_value=500,
        help="The maximum number of iterations of the power method when "
        "algorithm='nipals'. Ignored otherwise.",
    ).tag(config=True)

    tol = tr.Float(
        default_value=1.0e-6,
        help="The tolerance used as convergence criteria in the power method:"
        "the algorithm stops whenever the squared norm of u_i - u_{i-1} "
        "is less than tol, where u corresponds to the left singular vector.",
    ).tag(config=True)

    # ----------------------------------------------------------------------------------
    # Initialization
    # ----------------------------------------------------------------------------------
    def __init__(
        self,
        *,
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

        self._reset_backend_estimator()

    def _reset_backend_estimator(self):
        """Initialize the sklearn PLS backend from current configuration."""
        self._plsregression = cross_decomposition.PLSRegression(
            n_components=self.n_components,
            scale=self.scale,
            max_iter=self.max_iter,
            tol=self.tol,
        )

    # ----------------------------------------------------------------------------------
    # Private methods (overloading abstract classes)
    # ----------------------------------------------------------------------------------

    def _fit(self, X, y):
        # this method is called by the abstract class fit.
        # Input X and Y are np.ndarray
        self._reset_backend_estimator()
        self._plsregression.fit(X, y)
        self._x_weights = self._plsregression.x_weights_.T
        self._y_weights = self._plsregression.y_weights_.T
        self._x_loadings = self._plsregression.x_loadings_.T
        self._y_loadings = self._plsregression.y_loadings_.T
        self._x_scores = self._plsregression.x_scores_
        self._y_scores = self._plsregression.y_scores_
        self._x_rotations = self._plsregression.x_rotations_.T
        self._y_rotations = self._plsregression.y_rotations_.T

        self._coef = self._plsregression.coef_.T
        self._intercept = self._plsregression.intercept_
        self._n_iter = self._plsregression.n_iter_
        self._n_feature_in = self._plsregression.n_features_in_

        # todo: check self.feature_names_in = self._plsregression.feature_names_in_

        # for compatibility with superclass methods
        self._n_components = self.n_components

    def _fit_transform(self, X, y=None):
        # Learn and apply the dimension reduction on the train data.
        #
        return self._plsregression.fit_transform(X, y)

    if Version(sklearn_version) < Version("1.5"):

        def _inverse_transform(self, X, Y_transform=None):
            # Transform data back to its original space.
            return self._plsregression.inverse_transform(X, Y=Y_transform)
    else:

        def _inverse_transform(self, X, y=None):
            # Transform data back to its original space.
            return self._plsregression.inverse_transform(X, y=y)

    if Version(sklearn_version) < Version("1.5"):

        def _transform(self, X, Y=None):
            # Apply the dimension reduction.
            return self._plsregression.transform(X, Y)
    else:

        def _transform(self, X, y=None, copy=True):
            # Apply the dimension reduction.
            return self._plsregression.transform(X, y=y, copy=copy)

    def _predict(self, X):
        # Predict targets of given samples.
        return self._plsregression.predict(X)

    def _fit_backend(self, X, Y):
        """Fit a fresh backend on arrays without storing NDDataset fit state."""
        self._reset_backend_estimator()
        self._plsregression.fit(X, Y)

    def _score(self, X, Y, sample_weight=None):
        # this method is called by the abstract class score.
        # Input X, Y, sample_weights are np.ndarray
        return self._plsregression.score(X, Y, sample_weight=sample_weight)

    # ----------------------------------------------------------------------------------
    # Public methods and properties specific to PLSRegression
    # ----------------------------------------------------------------------------------
    def fit(self, X, Y):
        """
        Fit the PLSRegression model on X and Y.

        Parameters
        ----------
        X : `NDDataset` or :term:`array-like` of shape (:term:`n_observations`, :term:`n_features`)
            Training data.
        Y : :term:`array-like` of shape (n_samples,) or (n_samples, n_targets)
            Target vectors, where n_samples is the number of samples and n_targets is the number of response variables.

        Returns
        -------
        self
            The fitted instance itself.

        See Also
        --------
        fit_transform : Fit the model with an input dataset ``X`` and apply the dimensionality reduction on ``X``.

        """
        if isinstance(X, NDDataset):
            n_features = X.shape[-1]
            masked_features = self._analysis_full_columns(X.mask)
        else:
            values = np.ma.asarray(X)
            n_features = values.shape[-1]
            masked_features = self._analysis_full_columns(
                np.ma.getmaskarray(values),
            )
        if masked_features is None:
            masked_features = np.zeros(n_features, dtype=bool)
        else:
            masked_features = np.array(masked_features, dtype=bool, copy=True)

        fitted = super().fit(X, Y)
        masked_features.flags.writeable = False
        self._fit_masked_feature_columns = masked_features
        return fitted

    @property
    @_wrap_ndarray_output_to_nddataset(
        units=None,
        title=None,
        typey="components",
        analysis_role="loadings",
    )
    def x_loadings(self):
        return self._x_loadings

    @property
    @_wrap_ndarray_output_to_nddataset(
        meta_from="_Y",
        units=None,
        title=None,
        typey="components",
        analysis_role="loadings",
    )
    def y_loadings(self):
        return self._y_loadings

    @property
    @_wrap_ndarray_output_to_nddataset(
        units=None,
        title=None,
        typex="components",
        analysis_role="scores",
    )
    def x_scores(self):
        return self._x_scores

    @property
    @_wrap_ndarray_output_to_nddataset(
        meta_from="_Y",
        units=None,
        title=None,
        typex="components",
        analysis_role="y_scores",
    )
    def y_scores(self):
        return self._y_scores

    @property
    @_wrap_ndarray_output_to_nddataset(
        units=None,
        title=None,
        typey="components",
        analysis_role="rotations",
    )
    def x_rotations(self):
        return self._x_rotations

    @property
    @_wrap_ndarray_output_to_nddataset(
        meta_from="_Y",
        units=None,
        typey="components",
        analysis_role="rotations",
    )
    def y_rotations(self):
        return self._y_rotations

    @property
    @_wrap_ndarray_output_to_nddataset(
        units=None,
        typey="components",
        analysis_role="weights",
    )
    def x_weights(self):
        return self._x_weights

    @property
    @_wrap_ndarray_output_to_nddataset(
        meta_from="_Y",
        units=None,
        typey="components",
        analysis_role="weights",
    )
    def y_weights(self):
        return self._y_weights

    @property
    def coef(self):
        coef = NDDataset(self._coef)
        coef.dims = ["x", "y"]
        try:
            y_coord = None
            if self._Y.coordset is not None and self._Y.ndim > 1:
                y_coord = self._Y.coordset[self._Y.dims[-1]].copy()
        except (AttributeError, IndexError, TypeError):
            y_coord = None
        coef.set_coordset(
            y=y_coord,
            x=self._X.x,
        )
        return coef

    @property
    def intercept(self):
        intercept = NDDataset(self._intercept)
        try:
            coord = self._Y.coordset[0]
            if coord is not None:
                if coord.labels is not None:
                    labels = coord.labels
                else:
                    labels = [f"#{i + 1}" for i in range(self._Y.shape[-1])]
                intercept.dims = ["j"]
                intercept.set_coordset(
                    j=Coord(None, labels=labels, title="targets"),
                )
        except (TypeError, IndexError, AttributeError):
            pass
        return intercept

    @property
    def n_iter(self):
        return self._n_iter

    # ----------------------------------------------------------------------------------
    # Result object
    # ----------------------------------------------------------------------------------
    def _get_components(self):
        raise AttributeError(
            "PLSRegression has no single 'components' matrix. "
            "Use the 'x_loadings', 'x_weights', or 'x_rotations' "
            "property depending on the analysis context."
        )

    @property
    def result(self):
        if not self._fitted:
            raise NotFittedError(
                "This PLSRegression instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this property."
            )
        return AnalysisResult(
            estimator="PLSRegression",
            parameters={
                "n_components": self.n_components,
                "scale": self.scale,
                "max_iter": self.max_iter,
                "tol": self.tol,
            },
            outputs={
                "x_scores": self.x_scores,
                "x_loadings": self.x_loadings,
                "x_weights": self.x_weights,
                "x_rotations": self.x_rotations,
                "y_scores": self.y_scores,
                "y_loadings": self.y_loadings,
                "y_weights": self.y_weights,
                "y_rotations": self.y_rotations,
                "coef": self.coef,
                "intercept": self.intercept,
            },
            diagnostics={
                "n_iter": self._n_iter,
                "n_features_in": self._n_feature_in,
            },
        )


if __name__ == "__main__":
    pass
