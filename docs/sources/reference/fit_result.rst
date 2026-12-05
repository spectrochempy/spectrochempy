Fit results
===========

``Optimize.result`` returns the canonical fitted outputs, diagnostics and
uncertainty. Its ``parameters`` mapping describes the estimator configuration.
For Python 1D models only, ``params`` provides read-only named fitted estimates;
see :ref:`python_parameter_estimates` for the qualification and status rules.

Notebook display and text reports
-----------------------------------

In a notebook, leave the result as the last expression of a cell to display
the HTML fit summary and parameter table:

.. code-block:: python

    result = opt.result
    result

The summary distinguishes the solver's success flag from the physical
stationarity diagnostic. The table shows fitted values, units where declared,
free/fixed/linked status and the existing standard-error availability and
reason. An em dash means unavailable or not applicable, never zero error.
Linked errors remain qualified local first-order approximations.

Diagnostics, free-parameter uncertainty/correlations, output descriptions and
initial configuration are in collapsible sections. Large arrays and long
configuration values may be abbreviated; inspect the corresponding result
properties for the complete values. Undefined matrix entries remain NaN.
Rendering an existing result does not refit, recompute covariance, change
uncertainty eligibility or infer units.

COMMON shows resolved free, fixed and linked values with existing free errors;
its linked errors remain unavailable. Peak-based ND shows the free parameter
vector; fixed/linked peak configuration remains in ``result.peaks``. Callbacks
show their named fitted quantities, and projected amplitudes are identified
separately. These displays do not add ``params`` or other public outputs to
historical results. Other estimator result displays are unchanged.

For terminal sessions and logs, ``opt.report()`` still returns plain text:

.. code-block:: python

    print(opt.report())

Result properties
-----------------

.. autoclass:: spectrochempy.analysis._base._result.FitResult
    :members: params, covariance, variance, stderr, correlation, confidence_intervals, confidence_level
    :inherited-members: parameters, outputs, diagnostics
