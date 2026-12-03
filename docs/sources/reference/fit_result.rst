Fit results
===========

``Optimize.result`` returns the canonical fitted outputs, diagnostics and
uncertainty. Its ``parameters`` mapping describes the estimator configuration.
For Python 1D models only, ``params`` provides read-only named fitted estimates;
see :ref:`python_parameter_estimates` for the qualification and status rules.

.. autoclass:: spectrochempy.analysis._base._result.FitResult
    :members: params, covariance, variance, stderr, correlation, confidence_intervals, confidence_level
    :inherited-members: parameters, outputs, diagnostics
