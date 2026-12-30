Python models for one-dimensional fitting
=========================================

``Model`` and additive profiles feed the same canonical definition and fitting
infrastructure as the ``Optimize`` script DSL. The DSL remains supported.
This entry point is for scalar-parameter, real 1D functions; the existing
``peaks=...`` and full-grid ``model=callback, parameters=...`` entries retain
their separate ND contracts.

``GaussianModel``, ``LorentzianModel``, ``PseudoVoigtModel`` and ``VoigtModel``
construct continuous peak models; ``LinearModel`` adds a background.
``Model(function, prefix=...)`` wraps a personal function. Lowercase profile
functions also evaluate these continuous kernels directly; their legacy calls
remain available during deprecation. Unmarked COMMON scripts retain their published conventions.
The explicit ``continuous-1`` script entry described below uses the new models.

Start with the executable :doc:`fitting_quickstart` for a complete workflow.
The examples below use this small synthetic dataset; replace it with your
one-dimensional ``NDDataset`` when fitting experimental observations.

.. code-block:: python

    import spectrochempy as scp

    position = scp.Coord.linspace(
        1560.0, 1670.0, 221, title="position", rounding=False
    )
    ds = (
        scp.gaussian(position, height=3.0, center=1600.0, fwhm=10.0)
        + scp.gaussian(position, area=12.0, center=1630.0, fwhm=10.0)
        + 0.1
    )
    ds += scp.normal(scale=0.01, size=position.size, seed=7)
    ds.title = "response"

Two linked peaks and a background
---------------------------------

.. code-block:: python

    model = (
        scp.GaussianModel(prefix="p1_", height=3, center=1600, fwhm=10)
        + scp.GaussianModel(prefix="p2_", area=12, center=1630, sigma=4)
        + scp.LinearModel(prefix="bg_")
    )
    params = model.make_params(bg_slope=0, bg_intercept=0.1)
    _ = params["p1_fwhm"].set(min=1, max=30)
    _ = params["p2_sigma"].set(expr="p1_sigma")
    _ = params["p1_center"].set(vary=False)
    opt = scp.Optimize(model=model, initial_params=params, bounds_mode="native").fit(ds)
    _ = opt.plot()
    opt.result

``initial_params`` supplies the starting parameters for a Python model.
The earlier ``params`` keyword remains supported as an alias; do not pass
both. This does not change ``parameters`` for other fitting paths or the
methods and result attributes used to inspect fitted parameters.

.. _continuous_script_models:

Continuous model scripts
------------------------

A script starting with ``CONVENTIONS: continuous-1`` selects the same continuous
models and parameter graph as the Python entry. Without that header, scripts
keep their historical conventions. ``CONVENTIONS: legacy-1`` explicitly selects
the historical route and remains in its adjusted rendering. Unknown versions,
repeated headers or a header after declarations are errors, never a fallback.
Comments and blank lines can precede the header.

.. code-block:: python

    script = """CONVENTIONS: continuous-1
    COMMON:
        $ shared_sigma: 4, 1, 12
    MODEL: p1
    shape: GaussianModel
        $ height: 3, 0, 10
        * center: 1600
        > sigma: shared_sigma
    MODEL: p2
    shape: GaussianModel
        $ area: 18, 0, 100
        * center: 1630
        > sigma: p1_sigma
    MODEL: bg
    shape: LinearModel
        * slope: 0
        $ intercept: 0, -1, 1
    """
    opt = scp.Optimize(script=script, bounds_mode="native").fit(ds)
    _ = opt.plot()
    opt.result

The supported shapes are ``GaussianModel``, ``LorentzianModel``,
``PseudoVoigtModel``, ``VoigtModel``, ``LinearModel``, ``ConstantModel``,
``PolynomialModel`` and ``SigmoidModel``. Every physical input
must be explicit, using the same exclusive groups and conventions in the table
below. A linear background requires both slope and intercept; it uses absolute
coordinates rather than the historical centered polynomial baseline.

``$ name: value`` or ``$ name: value, min, max`` declares a free parameter;
``*`` declares a fixed parameter with the same syntax. ``none`` denotes an absent
bound. Values, bounds and expression constants must be finite decimal literals, including scientific
notation, within the qualified float64 precision. Expressions belong to
``> name: expression``, without competing bounds or an initial value.
Bounds required by a model domain remain explicit.

Labels and COMMON names are lowercase Python identifiers starting with a letter.
Each component input becomes ``label_name``; COMMON names remain raw. References
use those complete names, including protected computed quantities. Equal local
names never imply sharing. Expressions accept names, real numbers, parentheses
and ``+ - * / **``. Calls, attributes and indexing are rejected. Duplicates,
unknown names, cycles and attempts to redefine computed quantities are errors.

This first script entry uses numerical magnitudes, without unit inference or
conversion. Unit fields, logarithmic coordinates, user-defined shapes and
additional expression functions are not supported here; use the Python entry
for its qualified typed contracts. The continuous script cannot be combined
with ``model``, ``params``, ND/grid configuration, legacy constraints,
``usermodels`` or ``warm_start=True``. Like composable Models, it uses
``amplitude_mode="area"``, ``autobase=False`` and ``autoampl=False`` when omitted
and rejects incompatible explicit values. Here ``area`` means raw profile
calculation; each shape still chooses height or area independently.
The existing Model method, bounds and initial-domain rules apply: transform
mode requires strictly interior starts, while native mode admits its qualified
closed endpoints.

``initial_script`` preserves the original continuous text, including comments
and line endings. It is read-only and returns ``None`` for other fitting routes.
``initial_params`` remains an independent initial configuration. After fitting,
``script`` renders adjusted free values at full float64 precision, preserving
version, order, bounds, fixed values and original expressions. Computed
quantities are rebuilt, not written as redundant inputs. The result, reports,
plots and named uncertainties come from the same ``FitResult`` as Python.

Save ``initial_script`` to preserve the starting definition, or ``script`` to
retain the adjusted values, as UTF-8 text. Read the text into a new Optimize;
it does not include datasets, masks, units, solver options or uncertainty data.
A fitted parameter may lie on a bound that is invalid as a new initial value:
reloading then reports an error instead of moving the value or changing bounds.
A refit on the same estimator uses its current prepared parameters, as for a
Python Model; create another estimator from ``initial_script`` to restart.
Replacing the script of an existing continuous estimator is refused. Unmarked
historical scripts keep their assignment and rendering behavior.

For an executable fit and text round trip, see
:ref:`sphx_glr_gettingstarted_examples_gallery_auto_examples_analysis_c_curvefitting_plot_continuous_script.py`.

Continuous profile conventions
------------------------------

Choose exactly one explicit initial value in each alternative group. Supply
``center`` at construction or in ``make_params`` before fitting. There are no
physical defaults, guessed centers, default mixtures or implicit width bounds.
A ``Parameter`` can supply a fixed or linked input instead of a scalar.

.. list-table::
   :header-rows: 1

   * - Model
     - Explicit inputs, plus center
     - Protected computed quantities
   * - ``GaussianModel``
     - ``area`` or ``height``; ``fwhm`` or ``sigma``
     - Other intensity and width
   * - ``LorentzianModel``
     - ``area`` or ``height``; ``fwhm`` or ``gamma``
     - Other intensity and width
   * - ``PseudoVoigtModel``
     - ``area`` or ``height``; ``fwhm``; ``gaussian_fraction``
     - Other intensity
   * - ``VoigtModel``
     - ``area`` or ``height``; ``sigma``; ``gamma``
     - Other intensity, ``gaussian_fwhm``, ``lorentzian_fwhm``

``area`` is the signed integral over the real axis; ``height`` is the signed
value at the center. Gaussian ``fwhm = sqrt(8*ln(2))*sigma`` is exact, and
Lorentzian ``fwhm = 2*gamma`` with gamma the HWHM. Values at a coordinate do
not depend on the sampling step or sampled maximum. Pseudo-Voigt mixes
unit-area profiles with a common FWHM; ``gaussian_fraction`` is a Gaussian
**area** fraction, including in height mode. No pseudo-Voigt sigma is defined.
Voigt convolves Gaussian sigma and Lorentzian gamma; there is no mixture
fraction or total FWHM output.

A free width requires an explicitly chosen ``min > 0``; a free mixture requires
explicit bounds within ``[0, 1]``. Fixed or linked zero Voigt widths admit a pure
profile, but both zero is invalid. All values and intermediate conversions must
be representable in float64. Voigt also requires representable positive interior
densities; underflow/overflow is refused rather than rescued by a different kernel.
The existing coordinate precision and mask handling remain in effect.

Computed nodes are usable in explicit acyclic links, such as ``q_sigma`` linked
to ``p_sigma`` when the first peak is defined in FWHM. Their definitions are
owned by the model: overriding their value, expression, bounds, unit or free
status is rejected during validation. Select a different constructor mode to
change independent variables. ``initial_params`` remains an independent mutable
copy; fitted values and eligible local errors use ``result.params``. Cycles,
unknown references, invalid domains/units and unused auxiliaries are errors.
No free covariance dimension is added for a computed quantity.

For typed profiles, supply both ``axis_unit`` and ``signal_unit``. Width and
center use the axis unit, height the signal unit and area their product; the
fraction is dimensionless. Scalars are magnitudes in kernel units. A typed
``Parameter`` needs an explicit compatible unit, every typed input its explicit
``backend_unit``, and every free input its positive ``diagnostic_reference``.
These are the existing :ref:`M4 rules <python_model_units>`; no units or physical
scales are inferred from data. A typed background can be an explicitly typed
personal ``Model`` function.

Published functions and COMMON
------------------------------

These models replace the development-only ``GaussianModel(amplitude/width)``
interface before its first release. No alias reinterprets those keywords.
The ``scp.gaussian``, ``scp.lorentzian``, ``scp.pseudovoigt`` and ``scp.voigt``
helpers evaluate the same continuous kernels directly, without constructing an
estimator. Supply ``center``, exactly one of ``height``/``area``, and the same
explicit width/fraction choices as the corresponding model above. Voigt uses
both ``sigma`` and ``gamma``, with either zero allowed but not both; there is no
total Voigt FWHM. Pseudo-Voigt uses a Gaussian **area** fraction and a common
exact FWHM, also in height mode.

.. code-block:: python

    x = scp.Coord.linspace(1560, 1680, 481, units="cm^-1")
    peak = scp.gaussian(
        x, center=1600, height=1.0, sigma=12.0,
        axis_unit="cm^-1", signal_unit="dimensionless",
    )
    _ = peak.plot()

Bare numerical vectors need no units in untyped mode. For quantities or
unit-bearing coordinates/datasets, declare both ``axis_unit`` and
``signal_unit`` explicitly. They specify computation units; area has units
signal times axis. Compatible quantities are converted on copies. Unknown
units and affine units are refused in this first continuous function contract.
``Coord`` and one-dimensional ``NDDataset`` inputs return independent datasets,
retaining abscissa coordinates, units and masks. A dataset uses its coordinate
when present, otherwise its data as abscissae. Numerical vectors return arrays,
or quantities when explicit units are supplied. The entire coordinate vector
must be finite, including masked positions. Changing grid spacing does not
rescale a continuous area or height.

Historical positional calls, omitted historical defaults and the old keywords
``ampl``, ``pos``, ``width``, ``ratio`` and ``normalized`` remain available with
``DeprecationWarning``. No removal version is scheduled. These calls retain
their historical numerical kernel and return contract; classes such as
``gaussianmodel`` and COMMON are unchanged. Any mix of historical and continuous
parameters is rejected, including a historical positional value with a new
keyword. For example, ``height=1, width=2`` and ``ampl=1, sigma=2`` are errors.
Both ``height`` and ``area``, or both alternative widths, are errors even if
consistent. Unknown keywords are errors in either convention; they are no
longer silently ignored.

In particular, normalized historical Gaussian ``ampl`` includes
``abs(x[1]-x[0])`` and uses ``sigma=width/2.3548``; it is not continuous
``area`` or the exact new ``fwhm``. Reproducing fixed values requires the
actual first grid step (also on irregular/inverted grids), not a quadrature
rule. Historical pseudo-Voigt uses distinct exact Gaussian/Lorentzian widths;
its fraction does not automatically transfer to the continuous area fraction.
Voigt's old ``ratio`` partitions convolution widths, and its non-normalized
height depends on the sampled maximum. Do not copy amplitudes, widths, bounds
or links between conventions without the corresponding qualification. Existing
scripts are not silently converted by this function transition.

``LinearModel`` is ``slope*(x-origin) + intercept``, with ``origin=0`` by
default. The origin is fixed at model construction and is not an optimized
parameter; a numeric origin uses ``axis_unit`` when supplied. Intercept has
intensity magnitudes, slope intensity per coordinate magnitude. It is an explicitly fitted
additive component, with no automatic subtraction or intensity rescaling.

Backgrounds and logistic transitions
---------------------------------------

``ConstantModel(level=...)`` adds a signed constant. It has no total area or
peak-width interpretation. Supply the initial level at construction or in
``make_params``; there is no automatic baseline estimation.

``PolynomialModel(degree, origin=..., axis_scale=...)`` evaluates
``c0 + c1*z + ... + cN*z**N``, where ``z=(x-origin)/axis_scale``.
Choose an integer degree from 0 through 10 and supply every coefficient with
``make_params``. There is no global amplitude multiplying the coefficients.
The explicit positive scale and fixed origin do not depend on sampling, masks
or the midpoint of the coordinate vector. Choosing a suitable scale can improve
conditioning, but high degrees can still be ill-conditioned or unidentifiable.
For positive degree, normalized coordinates must remain finite and must not
underflow a nonzero displacement to zero. Nonrepresentable polynomial
intermediates are refused; this is not an extended-range evaluator. The logistic
kernel admits saturation at its plateaus, including ratios outside float64 range.

Degree, origin and axis scale are fixed parameters visible in ``initial_params``
and ``result.params``. They cannot have bounds, expressions or estimation
coordinates. Changing the degree requires another model. The fixed origin and
scale values can be updated explicitly in the parameters before creating
Optimize; no value is inferred. Coefficients retain the ordinary free/fixed,
bound and link rules. A constant can instead be expressed as degree zero;
avoid fitting both a free constant and a free polynomial ``c0`` in the same
composition, since they are redundant.

``SigmoidModel(step=..., center=..., width=...)`` evaluates the logistic law
``step*expit((x-center)/width)`` with a numerically stable kernel. Its left
plateau is zero and its right plateau is ``step``. A negative step gives a
descending transition; add a constant for an independent vertical background.
The value at center is ``step/2``. Width is the positive logistic scale, not a
FWHM or the old helper's ``asym``. A free width requires an explicit positive
lower bound. Step, center and width must have initial declarations; none is
guessed. There are no owned area, peak-height or derived-width outputs.

For example, with numerical coordinate magnitudes around 1500:

.. code-block:: python

    model = (
        scp.ConstantModel(prefix="bg_", level=0.2)
        + scp.PolynomialModel(2, origin=1500, axis_scale=500, prefix="p_")
        + scp.SigmoidModel(prefix="s_", step=0.8, center=1600, width=50)
    )
    params = model.make_params(
        p_c0=scp.Parameter(0, vary=False), p_c1=0.1, p_c2=0.02
    )
    params["s_width"].set(min=5, max=150)
    opt = scp.Optimize(model=model, initial_params=params, bounds_mode="native").fit(ds)
    _ = opt.plot()
    opt.result

All three models accept the complete ``axis_unit``/``signal_unit`` pair.
The constant level, polynomial coefficients and sigmoid step use signal units;
origin, axis scale, center and sigmoid width use axis units, so ``z`` and the
logistic argument are dimensionless. Degree uses the dimensionless kernel unit.
Fixed constructor configuration calculates in the explicitly chosen kernel
units. Other typed parameters follow the existing backend-unit and free physical
reference rules below. Typed and untyped models cannot be mixed. Results,
eligible local linked uncertainties and configuration copies use the same
canonical infrastructure as the peak models.

The numerical ``continuous-1`` dialect also accepts these three shapes. Constant
requires ``level``; sigmoid requires ``step``, ``center`` and ``width``.
Polynomial requires ``* degree``, ``* origin``, ``* axis_scale`` and exactly
``c0`` through ``cN``. Its configuration fields must be fixed, without bounds
or links; for example:

.. code-block:: text

    CONVENTIONS: continuous-1
    MODEL: background
    shape: PolynomialModel
        * degree: 2
        * origin: 1500
        * axis_scale: 500
        $ c0: 0.2
        $ c1: 0.1
        $ c2: 0.02

The existing full-precision render/reload rules apply, including the fixed
configuration. This numerical dialect does not encode the typed unit contract.
The historical ``polynomial``/``polynomialbaseline`` keep their grid-dependent
centering and scaling. ``sigmoid``/``sigmoidmodel`` keep their historical
amplitude/width coupling. Neither old helper accepts this new model convention
implicitly, and no existing script is reinterpreted.

See :ref:`the complete background and transition example
<sphx_glr_gettingstarted_examples_gallery_auto_examples_analysis_c_curvefitting_plot_elementary_models.py>`
for generated data, reports, plots and equivalent script declarations.

A personal function
-------------------

.. code-block:: python

    def decay(x, amplitude, rate=0.5, offset=0.0):
        return amplitude * scp.exp(-rate*x) + offset

    model = scp.Model(decay, prefix="custom_")
    params = model.make_params(custom_amplitude=2.0)
    params["custom_rate"].set(min=0.001, max=10)
    opt = scp.Optimize(model=model, initial_params=params).fit(ds)

The function receives the numerical coordinate vector followed by positional
scalar arguments. It must return a finite real vector on that grid and should
be deterministic, without mutating external state. There is no implicit peak
normalization. Scalar defaults supply initial values; required arguments need
``make_params`` overrides. Variadic and keyword-only arguments are rejected.
Without an explicit input/output unit contract, values are finite real
magnitudes: quantities are not converted and expressions are not dimensionally
validated. The opt-in :ref:`explicit unit contract <python_model_units>` below
adds these checks for personal functions.

Names, parameters and links
---------------------------

Parameter names are lowercase Python identifiers. A prefix is empty or a
lowercase identifier ending in ``_``; it is prepended to each argument name.
Component prefixes must be unique, including the empty prefix. Addition
preserves component order and rejects duplicate prefixes or full-name
collisions. Reusing a Model or a Parameter object never creates sharing.

``make_params`` accepts scalar or ``Parameter`` overrides for known model names.
Scalar overrides retain the model's default bounds. A ``Parameter`` override
replaces its entire declaration. Unknown or missing required names are errors.
``Parameters.add`` can add an auxiliary scalar used by a link; unused
auxiliaries are rejected. Assignment and ``copy()`` copy declarations.

``Parameter.set(value=..., min=..., max=..., vary=...)`` updates initial
configuration atomically. Bounds are inclusive and must satisfy min < max;
use ``vary=False`` to fix a value, not equal bounds. Initial independent values
must lie within their bounds. None removes a bound.
Parameter declarations accept inclusive endpoint values. In the default
``bounds_mode='transform'``, Optimize requires free initial values strictly
inside finite bounds. The opt-in native mode below accepts endpoints. The
historical transform can have zero derivative exactly at an endpoint and
falsely stop there; transform mode rejects such Python initialization. Fixed
values may equal a bound. If a transform-mode fit ends exactly on a bound,
create another estimator with an interior start or select native mode before
refitting.

``set(expr="p1_fwhm")`` explicitly links a parameter. Expressions accept full
names, finite numerical literals, parentheses, unary signs, and ``+ - * / **``.
They may reference free, fixed or other linked parameters, including forward
references. Without a typed contract, unknown names, cycles, calls, attributes,
indexing and nonfinite or undefined initial expressions are rejected before fitting. A trial expression
or model outside its domain fails rather than being clipped silently.
The numerical-only Python interface keeps this arithmetic language. The typed
unit contract additionally qualifies ``exp``, ``log`` and ``sqrt``; it does not
broaden the historical DSL or the numerical-only Python language.

A link replaces the target's independent bounds and makes it nonvarying.
Bounds on a linked parameter are not supported: bound its source instead.
Supplying bounds together with ``expr`` is an error. ``set(expr=None)`` removes
the link and makes the parameter free unless ``vary`` is also supplied.
For example, a positive auxiliary difference can define an ordered center:

.. code-block:: python

    params.add("separation", value=30, min=1, max=100)
    params["p2_center"].set(expr="p1_center + separation")

Configuration and results
-------------------------

``Optimize`` copies the model topology and parameter declarations on entry.
Changing the supplied configuration later does not affect the estimator or
another fit. ``opt.initial_params`` returns a copy of that initial configuration.
The existing ``opt.params()`` method keeps its estimator-inspection meaning.
Repeated fitting follows the existing 1D behavior: the last solution is the
starting point, while ``initial_params`` stays unchanged. Create another
estimator to start again from the original declarations.

If all parameters are fixed or depend only on fixed values, an ordinary fit
evaluates the model and residuals without invoking a solver. It reports
``optimization_performed=False`` with an explanatory message; success means
that evaluation completed, not that parameters were optimized. No free-parameter
Jacobian, covariance or stderr is invented. This remains distinct from
``dry=True``, which retains the existing starting-model preview behavior.

Use the canonical ``opt.result`` for scientific outputs:

* ``fitted_parameters`` maps public names to physical fitted magnitudes,
  including fixed and linked values.
* ``parameter_names`` identifies the free parameters in covariance, stderr
  and confidence-interval order. ``opt.jacobian`` retains the raw residual
  Jacobian; its columns follow that same order. Transform mode uses optimizer
  coordinates. Native linear mode uses physical magnitudes; log declarations
  use the mixed solver coordinates described below.
* ``parameters`` remains the estimator run configuration, not a solution.
* ``fitted``, ``components``, ``residuals`` and diagnostics retain their
  existing meanings. Component rows follow addition order; internal component
  labels and generated script names are implementation details.

Uncertainty is a local free-parameter approximation in physical magnitudes.
The bound-transform derivatives are applied to the solver covariance; the raw
``opt.jacobian`` remains unchanged for compatibility. This applies equally to
Python and COMMON models. The approximation requires convergence, positive
residual degrees of freedom and a full-rank Jacobian. Covariance, stderr,
correlation and confidence intervals are unavailable when these conditions
fail, or when a fitted parameter is at or near a bound.
``diagnostics['covariance_reason']`` gives the exclusion reason, or ``None``
when available; ``covariance_coordinates='physical'`` and
``jacobian_coordinates='optimizer'`` identify the two coordinate systems in
transform mode. Native linear mode uses physical coordinates for both;
with log declarations the raw Jacobian remains in mixed solver coordinates
and only covariance and stderr are converted to physical magnitudes.
For successful native fits with more observations than free parameters and no
near-bound exclusion, a local sensitivity check compares physical Jacobians at
multiple representable step sizes with the retained solver Jacobian, using
feasible one-sided probes when needed. The comparison retains differences in
column magnitude so that disagreement remains visible in joint parameter
directions where correlated responses nearly cancel. If the joint check fails
at the initial scales and rounding uncertainty could explain the difference
between those scales, it can retry with larger feasible probes within the same
evaluation budget. The joint comparison can combine qualified columns from
the initial and larger probes.
When covariance is otherwise eligible but the comparison cannot establish stable
first-order sensitivity, covariance and
derived uncertainty are unavailable with
``covariance_reason='unresolved_parameter_sensitivity'``. This conservative
check detects substantial disagreement between the sampled derivatives; passing
it does not establish accuracy or global identifiability. Signals close to
roundoff relative to the observations and residuals require tighter agreement
and can remain unavailable even for an underlying linear model. If the physical
floating-point grid admits only one distinct feasible probe scale, covariance is
unavailable even for a linear model: samples on that grid cannot distinguish it
from some nonlinear models with zero local sensitivity. The check uses at most 48
additional residual evaluations per free parameter, each of which can invoke
multiple model components. These are reported as ``covariance_probe_evaluations``
and are separate from the solver and restart evaluation budget. They also
contribute to the total ``ncalls`` diagnostic.
The bound neighborhood is ``sqrt(machine epsilon)`` times the interval width
for two finite bounds, or times the maximum of one, the parameter magnitude
and the bound magnitude for one finite bound. This is a conservative
uncertainty qualification, not a test of physical stationarity. Historical
solver success alone can still include an erroneous stop at a bound; the
strictly interior starting-value requirement remains in place in transform mode.

.. _python_parameter_estimates:

Named fitted estimates
~~~~~~~~~~~~~~~~~~~~~~

For a Python 1D ``Model``, ``result.params[name]`` is an owned, read-only view
of the fitted parameters, in initial declaration order. It is separate from
``opt.initial_params`` and ``result.parameters`` (initial configuration).
Retaining a result keeps its estimates independent of later fits or changes to
legacy result dictionaries. For example, after the two-peak fit above:

.. code-block:: python

    result = opt.result
    width = result.params["p2_sigma"]
    width

Display the selected record directly for its name, value, declared unit and
readable uncertainty availability. Console output is concise. The numeric
attributes retain their full precision and the status attributes retain their
original codes; no parameter unit is inferred from its name.

Each record exposes:

* ``value``: exactly the canonical ``fitted_parameters[name]`` magnitude.
* ``unit``: the declared unit for a typed model; ``None`` for an untyped model
  means unknown, not dimensionless. No units are inferred from parameter names.
* ``kind``: ``'free'``, ``'fixed'`` or ``'linked'``.
* ``stderr``: the existing free standard error, or a qualified local
  first-order linked standard error in the same declared unit as ``value``.
  ``None`` means unavailable, never zero uncertainty.
* ``uncertainty_status`` and ``source_reason``: availability and, when the
  source is unavailable, its exclusion reason.

Linked propagation uses the already eligible physical free covariance once,
with the expression differential in declared units. It is admitted for the
qualified positive-definite or exactly zero source bank, without repairing,
reweighting or enlarging that matrix. A free error remains exactly the
corresponding ``result.stderr`` entry, including when the source lies outside
this additional propagation bank.

The statuses are ``'available'`` for a free error, ``'available_first_order'``
for a qualified linked error, ``'fixed'`` or ``'constant_relation'`` for
nonvarying quantities, and ``'first_order_flat'`` for a structurally active
relation with zero local differential. The last three carry ``stderr=None``;
flat first-order behavior does not establish zero experimental uncertainty.
``'source_unavailable'`` carries ``source_reason`` from the existing covariance
exclusion or ``'source_outside_bank'`` / ``'numeric_range'``. Individual
relations can instead report ``'unsupported_relation'``,
``'nonregular_relation'`` or ``'numeric_range'``. A refusal for one relation
does not hide another qualified linked error.

``diagnostics['derived_uncertainty_status']`` summarizes active linked targets:
``'available'``, ``'partial'``, ``'unavailable'`` or ``'not_applicable'`` when
there are none. Constants are excluded from that summary. These are local
linear approximations, sensitive to nonlinearity, domains and conditioning;
they do not establish global identifiability. Joint linked covariance matrices
and linked confidence intervals are not exposed. The existing covariance,
correlation and Student confidence-interval arrays keep their **free-only**
order and contract. COMMON and ND do not acquire this named view or linked
propagation.

In notebooks, leave ``opt.result`` as the last expression of a cell for the
rich fit summary and parameter table. It separates solver success from physical
stationarity and keeps detailed diagnostics, uncertainty and configuration in
collapsible sections. Missing standard errors remain explicit; they are not
shown as zero. See :doc:`../../reference/fit_result` for the display and route
limits. For terminal sessions and logs, ``print(opt.report())`` remains valid:
``report()`` returns plain text with the same estimates, statuses and reasons;
``plot()`` forwards to the existing ``plot_merit()`` view. Neither introduces a
second result object. See :doc:`../../reference/fit_result` for the returned
result interface.

For historical COMMON scripts, ``report()`` also lists resolved parameter
values, marks free/fixed/linked declarations and shows existing free-parameter
standard errors when available. It does not propagate errors to historical
links. For peak-based ND fits, rows follow ``result.parameter_names`` and
``result.parameter_units``; fixed and linked configuration stays in
``result.peaks``. Grid callbacks retain their named values, including fixed
quantities, and projected component amplitudes are identified separately.
Diagnostics retain the existing reasons for unavailable covariance. Reporting
does not add outputs to ``FitResult`` or change uncertainty eligibility.

Physical stationarity qualification
-----------------------------------

For 1D least-squares Python and COMMON fits, ``result.diagnostics`` also
reports a local physical-coordinate check, independently of the solver's
``success``, ``status`` and ``message``:

* ``physical_stationarity_status`` is ``'satisfied'``, ``'not_satisfied'``,
  ``'unavailable'`` or ``'not_checked'``.
* ``physical_projected_gradient`` is the largest absolute residual/Jacobian
  column cosine after projection onto feasible directions. A positive gradient
  exactly on a lower bound or a negative gradient exactly on an upper bound
  is projected out. A nearby strictly interior value retains both directions.
  The score is dimensionless; ``physical_stationarity_tolerance`` is ``1e-6``.
* ``physical_stationarity_reason`` explains an unavailable check, or reports
  ``'residual_at_roundoff'`` when every residual is at most 32 machine epsilons
  times the largest finite unmasked observed magnitude.
* ``stationarity_evaluations`` counts additional model calls used by this
  diagnostic. Regular interior fits use the retained Jacobian and signed
  transform derivatives, without extra model evaluations.

Near bounds, the check uses independent feasible physical probes because
the optimizer-coordinate Jacobian can lose the physical gradient there.
Three-point derivatives at two step sizes estimate derivative and roundoff
errors. Their estimated effect on the normalized gradient must be below a
quarter of the stationarity tolerance, and the resulting score interval must
lie entirely on one side of that tolerance. Otherwise the check is unavailable.
An ordinary one-sided check reuses
one probe and needs three model calls per column; a centered check needs four.
Probes evaluate copies of the fitted definition, including its parameter
links. Failed, nonfinite, flat or unresolved derivatives make the check
unavailable. Personal functions must remain deterministic.

The neighborhood triggering probes matches the conservative covariance
qualification above; it does not establish bound activity for projection.
Its one-sided absolute scale is expressed in the configured numerical
magnitudes; this is not unit-aware validation. This numerical first-order
check does not establish a global minimum or parameter identifiability.
An approximate boundary solution that is still strictly interior can fail
this check despite negligible remaining improvement. Finite probes are local
numerical estimates; interior columns retain the backend Jacobian approximation.
It does not change the solution, solver success, covariance policy or starting
values, and it does not retry an optimization. In particular, a historical
COMMON fit starting at an endpoint may still report solver success together
with ``physical_stationarity_status='not_satisfied'``. The strictly interior
starting-value requirement remains in place in the default transform mode.
Dry previews and all-fixed evaluations report ``'not_checked'``; solvers
without a retained least-squares Jacobian report ``'unavailable'``.
The existing ND diagnostics are unchanged.

Logarithmic estimation coordinates
----------------------------------

For positive parameters spanning several decades, the Python facade accepts
``scale="log"`` with an **explicit positive** ``log_reference``. Values,
``min`` and ``max`` remain physical magnitudes. The solver uses
``q = ln(p / log_reference)``; the reference has the same magnitude unit as p
and is not inferred from the initial value. ``min`` must be strictly positive,
the initial value must be positive and feasible, and ``max`` may be omitted.
Without a typed contract, no unit conversion is performed: quantities must be
converted to numerical magnitudes before constructing parameters. Typed
parameters below also accept a compatible quantity for ``log_reference``.

For a personal function ``decay(x, amplitude, rate, offset)`` and a dataset
whose coordinate magnitudes are in seconds:

.. code-block:: python

    model = scp.Model(decay)
    params = model.make_params(amplitude=2.0, rate=0.1, offset=0.0)
    params["rate"].set(
        min=0.001, max=10, scale="log", log_reference=1.0
    )
    opt = scp.Optimize(
        model=model, params=params,
        bounds_mode="native", method="least_squares",
    ).fit(ds)
    print(opt.result.fitted_parameters["rate"])
    print(opt.result.parameters["parameter_coordinates"]["rate"])

The rate and its reference are numerical magnitudes in inverse seconds in this
example. ``Parameter(..., scale="log", log_reference=...)`` and
``Parameters.add(..., scale="log", log_reference=...)`` accept the same
declaration. Linear coordinates remain the default. ``log_reference`` is
rejected for a linear declaration; selecting ``scale="lin"`` removes an old
reference unless a contradictory reference is explicitly supplied.

Log declarations require ``bounds_mode="native"`` and ``method="least_squares"``
or ``"leastsq"``. This is an explicit capability check, not an automatic solver
switch. The native stopping policy below is retained in solver coordinates;
log coordinates do not guarantee convergence, stationarity or faster fitting.
Overflow, underflow to zero, collapsed coordinates or a model-domain error
raise an error rather than clipping a solver proposal. A positive endpoint is
accepted under the native policy; this does not imply reliable convergence
from every endpoint.

An expression target has no independent estimation coordinate. Calling
``set(expr="source")`` removes its bounds and log declaration; supplying a
log declaration together with an expression is an error. Fixed log parameters
retain their declaration but do not add solver coordinates. All-fixed models
are evaluated without a solver. The supplied parameters and references are
copied on estimator entry; ``initial_params`` remains unchanged across fits.
A repeated fit starts from the last fitted physical values and retains the
explicit reference. Create another estimator to reuse the original start.

``result.parameters["parameter_coordinates"]`` records declarations using
public parameter names. Fitted values, covariance, stderr and local intervals
still describe physical free parameters in ``result.parameter_names`` order.
``opt.jacobian`` retains the raw mixed-coordinate Jacobian, labelled
``jacobian_coordinates="solver"``. Its log columns include ``dp/dq = p``;
the existing covariance machinery applies this derivative once. Free-uncertainty
exclusions remain unchanged; named linked estimates follow
:ref:`python_parameter_estimates`.

COMMON keeps its historical syntax; the rendered script lists physical values
but does not encode the Python log declaration. Preserve the Python parameters
for reproducibility. ND numeric ``scale`` remains numerical conditioning;
ND log syntax, dimensional expressions and a kinetic adapter are separate work.

Native bounds for one-dimensional least squares
-----------------------------------------------

``bounds_mode='native'`` is an explicit alternative for COMMON and composable
Python 1D fits using ``method='least_squares'`` or its ``'leastsq'`` alias.
The default ``'transform'`` preserves the historical engine and requires
strictly interior free starts in the Python facade. Parameter declarations
now validate their inclusive physical bounds; the estimator validates whether
its selected policy accepts an endpoint. A fixed parameter may equal a bound.

For example, with a 1D dataset ``ds``:

.. code-block:: python

    model = scp.LinearModel()
    params = model.make_params(
        slope=scp.Parameter(0, min=0),
        intercept=scp.Parameter(0, vary=False),
    )
    opt = scp.Optimize(
        model=model, initial_params=params, bounds_mode="native"
    ).fit(ds)
    opt.result

With linear declarations, native mode optimizes physical free magnitudes;
log declarations use the solver coordinates described above. Both use bounded
TRF, three-point finite differences and ``x_scale='jac'``. The policy sets
``ftol=None``, ``gtol=None``
and normally ``xtol=1e-12``: cost-change and absolute scaled-gradient stopping are disabled
because either can produce premature stops after endpoint initialization,
including small-signal fits. Relative step-size stopping remains enabled so
finite-difference gradient noise need not consume the entire evaluation budget
near an optimum. The evaluation budget is
``max_fun_calls`` or ``4 * max_iter``; exhausting it reports solver failure.
For large offsets on bounded coordinates that cannot be recentered, the solver
reduces ``xtol`` according to the interval and the initial solver scale, with a
floor above machine epsilon. The effective value is reported as ``solver_xtol``.
Three-point differences and physical stationarity probes require additional
model calls beyond the solver's ``nfev`` counter. Native mode may cost more
than the historical route. Restart is disabled by default.

The supplied initial configuration remains unchanged. As documented by
`SciPy least_squares <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html>`_,
TRF can adjust an endpoint internally to obtain a strictly feasible iterate;
this is not an application-level physical epsilon or a different declaration.
An exactly zero residual at the first evaluated point reports success with
``termination_policy='exact_initial_residual'``. After a step, an exactly
fitted, non-identifiable model can still exhaust the evaluation budget.
Inspect the physical stationarity and rank diagnostics in its solver result.

An entirely zero Jacobian with a finite, nonzero residual stops the solver
with a failure. The termination policy is ``'zero_initial_jacobian'`` at the
first evaluated point and ``'zero_jacobian'`` at a later accepted point.
The result retains that point, its residual and Jacobian, and the number of
solver evaluations, including rejected trials. Physical stationarity and
covariance are unavailable for this stop.

A step-size stop reports failure with
``termination_policy='partial_jacobian_descent'`` if a local
finite-difference probe along a zero Jacobian column lowers the residual sum
of squares (RSS) beyond roundoff. This check reuses the first stencil with
distinct residuals whose step is at most 64 times the initial stencil step.
Wider probes may still help resolve the derivative. The final parameters and
residual are retained, and physical stationarity and covariance are unavailable
for this stop.

For a start exactly on a bound, the solver can stop on step size without
leaving its initial interior iterate. If an inward probe from the initial
Jacobian stencil reduces the RSS beyond roundoff, SpectroChemPy reports
``success=False`` and ``termination_policy='initial_bound_descent'``.

Set ``native_restart=True`` together with ``bounds_mode='native'`` to allow a
single retry after any of these failures. Up to eight candidate points
are tried by moving one free coordinate within its finite solver bounds at a
time, by 5% or 50% of its interval. After a partial-Jacobian or initial-bound
descent stop, candidates must move a coordinate where a probe found descent
and reduce the RSS.
After an entirely zero Jacobian, a candidate with the same RSS is eligible
if local differences detect a finite, nonzero Jacobian column.
Selection skips candidate evaluations outside the numerical
range. The result retains the retry only if it improves the RSS beyond
roundoff. A retry with unrepresentable numerical calculations is discarded.
Solver success and uncertainty are evaluated for the retained result. The
option applies to the estimator instance.

The initial solve, candidate residual evaluations, sensitivity probes used
to select a restart, and retry share the evaluation budget.
``solver_nfev`` counts the two solver runs, including a discarded retry.
``restart_probe_evaluations`` reports the additional selection probes and
``restart_nfev`` is the part of ``solver_nfev`` spent on the retry. These counts
accompany ``restart_status`` when restart is enabled. The status reports whether
restart was unnecessary (``'not_needed'``), lacked budget
(``'insufficient_budget'``), had no eligible starting point
(``'no_candidate'``), or produced a result that was retained
(``'accepted'``) or discarded (``'discarded'``). As with a single solve,
the solver's own finite differences and the final stationarity diagnostic
can require additional model calls.

The backend suppresses only SciPy trust-region division warnings when the final
residual is exactly zero. Warnings from the model remain visible. An early stop
at the diagnostic roundoff floor is not part of this policy.

The local relative step-size criterion does not guarantee physical stationarity,
identifiability or a global optimum. Read the independent physical diagnostic
as well as solver success. In particular, an approximate constrained solution
can remain strictly interior: the physical check then retains both directions
and can report ``'not_satisfied'`` despite negligible remaining improvement.
A nearly exact fit can also retain a normalized gradient above its threshold
when its remaining residual is above the diagnostic roundoff floor. Solver
tolerances and the physical cosine diagnostic are different criteria.

``result.parameters['bounds_mode']`` records the selected policy. Native
optimizations also record ``solver_method='trf'``, ``termination_policy``,
``solver_gtol``, ``solver_xtol``, ``solver_optimality``, ``solver_nfev`` and
``solver_max_nfev``. The termination policy is ``'step'`` for ordinary solver
returns. The raw Jacobian is already physical, labelled
``jacobian_coordinates='physical'``. Covariance
uses the identity coordinate transform and the existing physical free order.
The default engine retains its raw optimizer-coordinate Jacobian. Neither
mode changes the existing exclusions for unavailable uncertainty, including
near-bound solutions. Python linked estimates follow :ref:`python_parameter_estimates`; COMMON
retains its existing uncertainty contract.

Native mode rejects simplex, basinhopping, legacy ``constraints``, ND peaks,
full-grid callbacks and named recovery/decay laws. Those routes keep their
existing policies. The existing ``solver_options`` mapping belongs to grid
callbacks and is not a native 1D options surface. Width positivity remains a
model-domain requirement, including ``min > 0`` for varying Gaussian widths.
Selecting native bounds alone adds no open/closed-bound syntax or unit-aware
expressions. Those dimensional checks require the explicit contract below. A new estimator is still needed to change topology;
initial/fitted ownership and the restrictions on historical automatic options
for composed Python models remain unchanged.

.. _python_model_units:

Models with explicit multiplicative units
-----------------------------------------

``Model(function, input_units=..., output_unit=...)`` declares the meaning of
**every original argument**, including the axis, and of the returned numerical
vector. The function still receives arrays and scalar magnitudes, with numeric
scalar defaults in its declared units. Its physical law is the author's
responsibility. Units, quantities and masks belong at the model/data boundary,
not inside the returned array. Numerical NumPy operations inside such a
callable are deliberate array interoperability; keep data preparation and
plotting on SCP datasets.

For example, for ``ds`` with coordinates in ms and observations in mV:

.. code-block:: python

    def ramp(time, gain=2.0, offset=0.5):
        return gain*time + offset

    model = scp.Model(
        ramp, prefix="signal_",
        input_units={"time": "s", "gain": "V/s", "offset": "V"},
        output_unit="V",
    )
    params = model.make_params(
        signal_gain=scp.Parameter(
            1500, min=500, max=5000,
            unit="mV/s", backend_unit="V/s",
            diagnostic_reference=2*scp.ur.V/scp.ur.s,
        ),
        signal_offset=scp.Parameter(
            0.4*scp.ur.V, min=0, max=1000,
            unit="mV", backend_unit="V",
            diagnostic_reference=0.5*scp.ur.V,
        ),
    )
    opt = scp.Optimize(model=model, initial_params=params, bounds_mode="native").fit(ds)
    _ = opt.plot()
    opt.result

The offset starts at **400 mV**. Function arguments, configured magnitudes and
calculation magnitudes have distinct explicit units:

* ``input_units`` and ``output_unit`` describe the numerical function. Each
  component converts its axis and parameters to those units, and its output to
  observation units before addition. Mapping keys are original argument names,
  without prefixes.
* ``Parameter.unit`` describes values, bounds and reported magnitudes. It is
  read-only: replace the complete declaration to change it. Compatible scalar
  SCP quantities are converted on entry; numerical values use this unit.
* ``backend_unit`` is the explicit compatible calculation unit. It is required
  for every typed parameter, including fixed, linked and auxiliary parameters.
  ``set(backend_unit=...)`` changes the calculation choice without reinterpreting
  the declared values. No SI unit or conditioning policy is inferred.
* ``diagnostic_reference`` is an explicit positive scalar SCP quantity for each
  free parameter, including a dimensionless quantity for dimensionless
  parameters. Fixed and linked parameters have no independent reference.

``make_params`` creates units from the explicit function contract. Scalar
initial overrides use those function units; a ``Parameter`` override replaces
its complete declaration and must state its own unit. Complete its backend
unit and, when free, physical reference before constructing Optimize. For
example, an existing typed declaration can be configured atomically with
``params["signal_gain"].set(backend_unit="V/s", diagnostic_reference=2*scp.ur.V/scp.ur.s)``.
Fixing or linking removes an old diagnostic reference unless a contradictory
reference is explicitly supplied.

This mode requires explicit ``bounds_mode="native"`` and one of its qualified
least-squares methods. It keeps that solver's stopping rules and the existing
M2 lin/log coordinates. ``diagnostic_reference`` is distinct from
``log_reference``: the latter defines ``ln(p/log_reference)`` for estimation;
the former defines ``p/diagnostic_reference`` for diagnostic probes and the
conservative covariance neighborhood. ``log_reference`` may be a compatible
quantity or a magnitude in ``unit``. Initial values and finite bounds must
remain distinct and representable after conversion.

The physical reference is not inferred from the initial value, bounds or units.
A positive but unsuitable reference can still leave probes unresolved. A
near-bound covariance remains unavailable, including for a strictly interior
point inside the conservative neighborhood. The existing neighborhood rule
is applied in the reference coordinates: with one finite bound it depends on
the reference and absolute magnitudes; with two finite bounds the reference
cancels from the interval-width rule. This is not a test of exact bound activity
or a change to the stopping policy. It does not guarantee a global optimum,
identifiability or numerical invariance for every choice of units and range.

Typed links, copies and results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prefixes, collisions and explicit ``expr`` sharing follow the same rules as
above. Typed and untyped components cannot be mixed. All model arguments,
outputs and used parameters need complete multiplicative units; ``None`` means
unknown, distinct from ``"dimensionless"``. Units must belong to the SCP
registry. Affine/logarithmic units and contextual dimension changes are refused.
Observations require an ``NDDataset`` with explicit compatible observation and
last-axis coordinate units. The existing real-component selection is retained.
Masks, coordinate order and the supplied data are preserved.

``exp``, ``log`` and ``sqrt`` accept one argument in typed expressions.
``exp`` and ``log`` require a dimensionless argument, ``log`` a positive one;
``sqrt`` accepts a nonnegative argument with compatible output dimensions.
Dimensioned powers require a literal integer exponent. Every numerical literal
is dimensionless, **including zero**: a duration plus ``0`` is invalid. Add a
fixed auxiliary with explicit units using ``params.add(..., unit=...,
backend_unit=..., vary=False)`` for a dimensioned constant, then reference it
in ``expr``. Invalid initial expressions are refused before fitting; invalid
trial expressions fail rather than being clipped. Linked uncertainty follows
the qualified local approximation described in :ref:`python_parameter_estimates`.

The numerical boundary is float64. Unsafe integer magnitudes, precision that
cannot be retained, nonfinite magnitudes and unrepresentable conversions are
refused. Functions must return finite unmasked numerical vectors, not quantities
or datasets. This first mode covers personal functions and their additive
composition. The continuous peak constructors above provide specialized
``axis_unit``/``signal_unit`` declarations, as does ``LinearModel``. Points/affine units,
ND contracts and global multispectrum fitting keep their separate scope.

Optimize copies configuration on entry. ``initial_params`` and
``result.parameters["initial_params"]`` retain the original declared
configuration; ``result.parameters["model_units"]`` records the function
contracts. Repeated fitting follows the existing last-solution starting
behavior described above. Changing caller configuration or a returned snapshot
does not change an estimator or another fit. The rendered script contains
internal backend magnitudes and is not a serialization of a typed model.

``result.fitted_parameters`` reports **declared** magnitudes for free, fixed and
linked values. ``result.parameter_units`` follows the free
``result.parameter_names`` order. Covariance, stderr and confidence intervals
also use declared magnitudes, including mixed-unit cross terms, with a single
residual-variance factor. They remain the existing local ``FitResult`` outputs.
An unrepresentable covariance transport gives ``None`` and
``covariance_reason="numeric_range"`` while preserving the fitted model.
All-fixed models evaluate without solver coordinates, references or invented
uncertainty.

The retained ``opt.jacobian`` stays in its solver space. Typed native linear
fits label it ``jacobian_coordinates="backend_physical"``: columns use the
explicit ``backend_unit`` of each free parameter. Log fits retain the mixed
``"solver"`` coordinates. Read backend units from the corresponding original
configuration; they need not equal ``result.parameter_units``. Only covariance
and fitted values are transported to declared units. Fitted/component/residual
datasets keep observation units; residual statistics retain their existing raw
magnitude convention, without absolute measurement weights or a second
normalization.

See the complete executable
:ref:`sphx_glr_gettingstarted_examples_gallery_auto_examples_analysis_c_curvefitting_plot_python_model_units.py`
for data generation, masked fitting, composition with a fixed dimensional link,
logarithmic estimation, reports and plots.

Historical options and scope
----------------------------

The new entry requires ``autobase=False``, ``autoampl=False`` and
``amplitude_mode='area'`` (its defaults). Here ``area`` selects raw function
evaluation with the existing profile convention; it does not change a custom
function's physical meaning. ``height`` is rejected because the historical
global height normalization would rescale personal functions and linear
backgrounds. Automatic baseline/scale estimation and amplitude guessing are
also rejected. Existing DSL defaults and behavior remain unchanged.

``model=Model(...)`` cannot be combined with ``script``, ``peaks``,
``shared_parameters``, ``parameters``, ``usermodels``, ``linear_amplitudes``,
``solver_options`` or ``warm_start=True``.
The legacy ``constraints`` container is also excluded; declare bounds and links
in ``params`` instead. ``params`` requires a Model object;
grid callbacks continue to use ``parameters``. Replace an estimator explicitly
to switch from Python topology to a script. Custom Python functions are not
serialized by a rendered script.

``scale='log'`` is supported under the native 1D policy described above, with
an explicit positive ``log_reference`` and positive physical bounds. It is
rejected under the historical transform policy. ND ``parameter_coordinates``
has its separate contract in :doc:`nd_log_parameters`; it does not change the
1D declaration syntax. Dimensional expressions require the explicit typed contract above. Linked uncertainty follows the qualified 1D result contract above. The reusable parameter facade does
not specify a kinetics model, multi-experiment input or a change to MCRALS.

See the executable :ref:`sphx_glr_gettingstarted_examples_gallery_auto_examples_analysis_c_curvefitting_plot_python_models.py`
example for a complete generated dataset and fit.
