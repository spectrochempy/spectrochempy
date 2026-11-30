Log coordinates for grid callbacks
==================================

``Optimize(model=callback, parameters=..., parameter_coordinates=...)``
fits a full multidimensional grid with explicit linear/log coordinates.
Callbacks can fit their full sum directly or project nonnegative amplitudes
with ``linear_amplitudes=True``.
The callback contract, masks, physical coordinates and observation support are
those of the existing full-grid fitting path. It does not introduce composition
of ``Model`` objects in ND, a kinetic-mechanism engine or multiple experiments.

Declare physical parameters and coordinates separately
------------------------------------------------------

``parameters`` retains initial values, bounds, units, fixed flags and numeric
``scale``. ``parameter_coordinates`` is a nonempty mapping keyed by independent
free parameter names. An omitted parameter remains linear. Each entry accepts:

* ``coordinate_transform``: ``"lin"`` (default) or ``"log"``;
* ``log_reference``: required explicitly for each log parameter, forbidden for
  linear parameters. Use a finite positive magnitude in the declared parameter
  unit or a compatible quantity, converted into that unit;
* ``normalization_scale``: finite positive conditioning. It is dimensionless
  in log coordinates (default 1), and an interval in the parameter unit for
  linear coordinates (default: the existing physical layout scale).

For example, if ``tau`` is declared in seconds with a strictly positive value
and lower bound:

.. code-block:: python

    coordinates = {
        "tau": {
            "coordinate_transform": "log",
            "log_reference": 1000 * scp.ur.ms,
            "normalization_scale": 1.0,
        },
    }
    fit = scp.Optimize(
        model=callback, parameters=parameters,
        parameter_coordinates=coordinates,
    ).fit(observed)

The reference converts to one second. A unitless parameter requires a
unitless reference; compatible dimensionless quantities are accepted. Units
with an additive origin are refused for log coordinates. There is no automatic
reference derived from the initial value. Physical values and bounds remain
physical, with a finite strictly positive lower bound for log parameters;
the upper bound may be infinite.

The solver uses ``q = ln(p / p_ref)`` and ``z = q / normalization_scale``.
In linear coordinates it uses ``z = p / normalization_scale``. The numeric
``scale`` in ``parameters`` keeps its physical meaning and remains in the
inference basis. It never becomes ``ln(p)`` or dimensionless log conditioning.
Supplying both an explicit physical ``scale`` and a linear
``normalization_scale`` is rejected. For the composable **1D** facade, the
existing ``Parameter.set(scale="log", log_reference=...)`` syntax is unchanged.

Validation and compatibility
----------------------------

When this option is selected, **all free initial values must be strictly
inside their bounds**, including parameters left linear. Unknown names,
fixed-parameter entries, unknown fields, explicit origins, invalid units and
unrepresentable coordinates are rejected before evaluating the callback.
No new ND expression or sharing mechanism is added. ``None`` or an absent
option preserves the historical path; an empty mapping is rejected.

This entry rejects peaks, composable ``Model`` objects, scripts, named recovery laws and concurrent ``solver_options['x_scale']``.
Existing grid exclusions remain: ``autobase=True``, ``autoampl=True``, ``dry=True``,
``amplitude_mode='area'`` and methods other than ``least_squares`` are refused.
``bounds_mode='native'`` remains specific to 1D and is refused here.
``warm_start`` retains its estimator reinitialization meaning; it does not
reuse a previous fit's adjusted values as initial parameters.

Projected nonnegative amplitudes
--------------------------------

With ``linear_amplitudes=True``, return an ordered mapping of named components
from the grid callback. The existing NNLS solver estimates nonnegative
coefficients at every residual evaluation; do not supply their initial values
or coordinate declarations. ``parameter_coordinates`` addresses only the
independent nonlinear parameters declared in ``parameters``, not the keys of
``result.amplitudes``. The strict-interior start rule applies to those declared
free nonlinear parameters, not to the projected coefficients, which can be zero.
If all nonlinear parameters are fixed, omit ``parameter_coordinates`` or use
``None``; an empty mapping or a coordinate targeting a fixed parameter is
still rejected.

.. code-block:: python

    fit = scp.Optimize(
        model=components, parameters=nonlinear_parameters,
        linear_amplitudes=True,
        parameter_coordinates={
            "tau": {"coordinate_transform": "log", "log_reference": 1 * scp.ur.s},
        },
    ).fit(observed)
    print(fit.result.amplitudes)
    print(fit.result.diagnostics["covariance_reason"])  # profiled_amplitudes

The coefficients are dimensionless multipliers of the component values; their
scientific interpretation depends on the normalization supplied by the
callback. Fitted components include these coefficients and sum to the fitted
matrix. ``Optimize.jacobian`` differentiates the **profiled residual** with
respect to nonlinear physical parameters, including the amplitudes' variation;
it does not hold amplitudes fixed while differentiating.

This local derivative interpretation requires a regular region of the active
set and rank. A classical two-sided derivative is not guaranteed at active-set
changes. ``active_amplitude_bounds`` retains the existing exact-zero convention,
which can be roundoff-sensitive near a switch. Rank-deficient component sets
are not made identifiable by projection. Covariance, stderr and confidence
intervals remain ``None`` with reason ``profiled_amplitudes``; no joint or
conditional uncertainty is invented. The nominal parameter/degrees-of-freedom
count still includes both nonlinear parameters and component coefficients;
it is not a claim about the effective rank. These are the existing projection
contracts, without a new active-set, stopping or restart policy.

Results and numerical policy
----------------------------

Physical configuration and coordinate declarations are copied on estimator
entry. Fits do not modify caller dictionaries or another estimator. A fresh
coordinate snapshot is prepared for each fit. ``result.parameters`` retains
canonical initial coordinate declarations separately from
``result.fitted_parameters``. Values, uncertainty arrays and
``Optimize.jacobian`` are physical, in ``result.parameter_names`` order and
``result.parameter_units``. Existing covariance exclusions and reasons remain;
no uncertainty propagation for linked parameters is introduced.

The backend remains bounded TRF with three-point differences, linear loss and
coordinate-owned ``x_scale=1``. The usual ``solver_options`` tolerances and
``diff_step`` apply in solver coordinates; SciPy stopping defaults remain
unchanged. Changing the reference translates q, so equal physical models do
not imply identical termination behavior, especially for initial q=0. Solver
success alone does not establish physical stationarity or identifiability.
No automatic restart, endpoint policy or fallback is added.

See :doc:`../../gettingstarted/examples/gallery/auto_examples_analysis/c_curvefitting/plot_nd_log_parameters`
for an executable recovery-grid example using public SCP operations, and
:doc:`../../gettingstarted/examples/gallery/auto_examples_analysis/c_curvefitting/plot_nd_projected_log_parameters`
for its projected-amplitude counterpart.
