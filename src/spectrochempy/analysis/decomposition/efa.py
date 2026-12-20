# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Module implementing the EFA (Evolving Factor Analysis) class."""

import numpy as np
import traitlets as tr

from spectrochempy.analysis._base._analysisbase import DecompositionAnalysis
from spectrochempy.analysis._base._analysisbase import NotFittedError
from spectrochempy.analysis._base._result import AnalysisResult
from spectrochempy.application.application import info_
from spectrochempy.utils.decorators import _wrap_ndarray_output_to_nddataset
from spectrochempy.utils.decorators import signature_has_configurable_traits

__all__ = ["EFA"]
__configurables__ = ["EFA"]


@signature_has_configurable_traits
class EFA(DecompositionAnalysis):
    """
    Evolving Factor Analysis (EFA).

    Evolving factor analysis (`EFA`) is a method that allows model-free resolution of
    overlapping peaks into concentration profiles and normalized spectra of components.

    Originally developed for GC and GC-MS experiments (See *e.g.,*
    :cite:t:`maeder:1986` , :cite:t:`roach:1992`), it is also suitable for
    analysis spectra such as those obtained by Operando FTIR for example.

    The model used in this class allow to perform a forward and reverse analysis of the
    input `NDDataset` .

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
    fit : Fit the EFA model on X.
    transform : Apply dimensionality reduction.
    fit_transform : Fit the model and apply dimensionality reduction.
    inverse_transform : Transform data back to its original space.

    Examples
    --------
    >>> # Init the model
    >>> model = scp.EFA()
    >>> # Read an experimental 2D spectra (N x M )
    >>> X = scp.read("irdata/nh4y-activation.spg")
    >>> # Fit the model
    >>> _ = model.fit(X)
    >>> # Display components spectra (2 x M)
    >>> model.n_components = 2
    >>> _ = model.components.plot(title="Component spectra")
    >>> # Get the abstract concentration profile based on the FIFO EFA analysis
    >>> c = model.transform()
    >>> # Plot the transposed concentration matrix  (2 x N)
    >>> _ = c.T.plot(title="Concentration")
    >>> scp.show()

    """

    # ----------------------------------------------------------------------------------
    # Configuration parameters (mostly defined in subclass
    # as they depend on the model estimator)
    # ----------------------------------------------------------------------------------
    cutoff = tr.Float(
        default_value=None,
        allow_none=True,
        help="Floor applied to f_ev and b_ev diagnostics; does not alter transform profiles.",
    ).tag(
        config=True,
    )

    n_components = tr.Int(
        allow_none=True,
        default_value=None,
        help="Number of components to keep.",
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
        # Call the super class for initialisation of the configuration parameters
        # to do before anything else!
        super().__init__(
            log_level=log_level,
            warm_start=warm_start,
            **kwargs,
        )

    def _fit(self, X, Y=None):
        # X has already been validated and eventually
        # preprocessed. X is now a nd-array with masked elements removed.
        # and this method should return _outfit
        # Y is not used but necessary to fit the superclass

        # max number of components
        M, N = X.shape
        K = min(M, N)

        percent_done_list = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        # ------------------------------------------------------------------------------
        # forward analysis
        # ------------------------------------------------------------------------------
        f = np.zeros((M, K))
        for i in range(M):
            s = np.linalg.svd(X[: i + 1], compute_uv=False)
            k = s.size
            f[i, :k] = s**2
            percent_done = int(i / (2 * M) * 100)
            if percent_done in percent_done_list:
                info_(f"Evolving Factor Analysis: {percent_done}% \r")
                del percent_done_list[0]
        # ------------------------------------------------------------------------------
        # backward analysis
        # ------------------------------------------------------------------------------
        b = np.zeros((M, K))
        for i in range(M - 1, -1, -1):
            # if some rows are masked, we must skip them
            s = np.linalg.svd(X[i:M], compute_uv=False)
            k = s.size
            b[i, :k] = s**2
            percent_done = int(100 - i / (2 * M) * 100)
            if percent_done in percent_done_list:
                info_(f"Evolving Factor Analysis: {percent_done} % \r")
                del percent_done_list[0]

        # store the components number (real or desired)
        self._n_components = K

        # return results
        return f, b

    # ----------------------------------------------------------------------------------
    # Private methods that should be most of the time overloaded in subclass
    # ----------------------------------------------------------------------------------
    def _transform(self, X=None):
        # X is ignored for EFA
        # Return concentration profile
        return self._get_conc()

    def _get_conc(self):
        f, b = self._outfit
        M = f.shape[0]
        K = self._n_components
        if self.n_components is not None:
            K = min(K, self.n_components)
        c = np.zeros((M, K))
        for i in range(M):
            c[i] = np.min((f[i, :K], b[i, :K][::-1]), axis=0)
        return c

    def _get_components(self):
        # compute the components from the original dataset and the EFA concentrations
        return np.dot(self._get_conc().T, self._X_preprocessed)

    # ----------------------------------------------------------------------------------
    # Public methods/properties
    # ----------------------------------------------------------------------------------
    def fit(self, X):
        """
        Fit the `EFA` model on a `X` dataset.

        Parameters
        ----------
        X : `NDDataset` or :term:`array-like` of shape (:term:`n_observations`, :term:`n_features`)
            Training data.

        Returns
        -------
        self
            The fitted instance itself.

        See Also
        --------
        transform : Apply dimensionality reduction.
        fit_transform : Fit the model and apply dimensionality reduction.

        """
        return super().fit(X, Y=None)

    def fit_transform(self, X, **kwargs):
        """
        Fit the model with X and apply the dimensionality reduction on X.

        Parameters
        ----------
        X : `NDDataset` or :term:`array-like` of shape (:term:`n_observations`, :term:`n_features`)
            Training data.

        Returns
        -------
        `NDDataset`
            Transformed data with shape (:term:`n_observations`, :term:`n_components`).

        Other Parameters
        ----------------
        n_components : `int`, optional
            The number of components to use for the reduction.

        """
        return super().fit_transform(X, **kwargs)

    def inverse_transform(self):
        """Not implemented."""

    @property
    @_wrap_ndarray_output_to_nddataset(
        units=None,
        title="eigenvalues",
        typex="components",
    )
    def f_ev(self):
        """Eigenvalues for the forward analysis ( `NDDataset` )."""
        f = self._outfit[0]
        if self.cutoff is not None:
            f = np.max((f, np.ones_like(f) * self.cutoff), axis=0)
        return f

    @property
    @_wrap_ndarray_output_to_nddataset(
        units=None,
        title="eigenvalues",
        typex="components",
    )
    def b_ev(self):
        """Eigenvalues for the backward analysis ( `NDDataset` )."""
        b = self._outfit[1]
        if self.cutoff is not None:
            b = np.max((b, np.ones_like(b) * self.cutoff), axis=0)
        return b

    # ----------------------------------------------------------------------------------
    # Result property
    # ----------------------------------------------------------------------------------
    @property
    def result(self):
        """
        ``AnalysisResult`` object wrapping the fitted EFA estimator.

        Returns
        -------
        AnalysisResult
            Container with ``parameters``, ``outputs``, and ``diagnostics``
            derived from the fitted estimator.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        """
        if not self._fitted:
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator."
            )

        parameters = {
            "cutoff": self.cutoff,
            "n_components": self.n_components,
        }

        outputs = {
            "f_ev": self.f_ev,
            "b_ev": self.b_ev,
            "components": self.components,
        }

        diagnostics = {}

        return AnalysisResult(
            estimator="EFA",
            parameters=parameters,
            outputs=outputs,
            diagnostics=diagnostics,
        )
