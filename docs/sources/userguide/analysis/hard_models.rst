.. _userguide.analysis.hard_models:

Fitting spectra with hard physicochemical models
================================================

A series of spectra often follows the bilinear model

.. math:: X = C S^T + E

Each row of :math:`X` is a spectrum, for example at one time. Each column of
:math:`C` is the concentration profile of one component, each column of
:math:`S` its spectrum, and :math:`E` holds the noise. This page considers
the case where a physicochemical model gives the profiles from a few
parameters :math:`k`, analytically or numerically: :math:`C = C(k)`. For a
reaction scheme, :math:`k` are the rate constants, and `ActionMassKinetics`
computes :math:`C(k)` by integration. The spectra :math:`S` remain unknown.

SpectroChemPy implements two methods for this problem: `VarPro` and
hard-soft `MCRALS`. Two how-to guides show them on the same data: the
:doc:`VarPro guide <varpro>` and the :doc:`hard-soft MCR-ALS guide
<mcr_kinetics>`.

Two methods
-----------

Both methods start from a guess of the parameters :math:`k` and refine it
iteratively. They differ in what :math:`k` is fitted to: the data :math:`X`
for `VarPro`, the concentration profiles estimated by the ALS steps for
hard-soft `MCRALS`. The figure below compares their iterations.

.. figure:: images/hard_models_algorithms.png
   :alt: Flowcharts of the VarPro and hard-soft MCR-ALS iterations
   :width: 100%

   The two methods, both started from a guess of the parameters :math:`k`.
   Yellow: the step that optimizes :math:`k`; blue: linear least squares;
   gray: the other steps.
   (a) `VarPro` adjusts :math:`k`
   to the data :math:`X`; the spectra follow from :math:`k` by linear least
   squares. (b) Hard-soft `MCRALS` adjusts :math:`k` to the profiles
   :math:`C_{ls}` estimated by the ALS steps.

VarPro
~~~~~~

`VarPro` fits the model directly to the data. It minimizes the lack of fit
over the parameters and the spectra:

.. math:: \min_{k,\,S} \lVert X - C(k) S^T \rVert^2

For fixed :math:`k`, the best spectra are the linear least-squares solution

.. math:: S^T(k) = C(k)^{+} X

where :math:`C^{+}` is the pseudo-inverse of :math:`C`. Replacing
:math:`S^T` by this solution leaves a problem in :math:`k` alone:

.. math:: \min_{k} \lVert X - C(k)\, C(k)^{+} X \rVert^2

This is the variable projection method of :cite:t:`golub:1973`, reviewed in
:cite:t:`golub:2003`. :cite:t:`maeder:1990` applied the same separation of
linear and nonlinear parameters to multiwavelength absorption data. The
algorithm is:

1. start from a guess of :math:`k`;
2. compute the profiles :math:`C(k)` with the model;
3. compute the spectra :math:`S^T(k) = C(k)^{+} X` and the residuals
   :math:`X - C(k) S^T(k)`;
4. let a nonlinear least-squares solver (a bounded trust-region method)
   choose a new :math:`k` that reduces the residuals, and repeat steps 2 to 4
   until convergence.

Eliminating the spectra has two consequences. (i) The solver handles a few
parameters instead of thousands of spectral values. (ii) The fit needs no
starting spectra or profiles, only a guess of the parameter values. The
current implementation applies no constraint to the spectra.

Hard-soft MCR-ALS
~~~~~~~~~~~~~~~~~

Hard-soft `MCRALS` :cite:p:`dejuan:2000` alternates least-squares steps on
the spectra and on the concentrations, and fits the model to the
concentrations in between. Starting from the profiles :math:`C(k)` of the
guess, each iteration has three steps:

1. the ALS step on the spectra computes :math:`S^T = C^{+} X` for the current
   profiles, with the constraints on the spectra, if any;
2. the ALS step on the concentrations computes the profiles that best fit
   :math:`X` for these spectra,
   :math:`C_{ls} = X S \left(S^T S\right)^{-1}`, then applies the
   constraints on the concentrations, if any;
3. the model step adjusts :math:`k` so that :math:`C(k)` comes as close as
   possible to these profiles, :math:`\min_k \lVert C_{ls} - C(k) \rVert^2`,
   and replaces the profiles by :math:`C(k)`.

With ``constraints=[...]``, the concentration constraints run in list order:
list `ModelProfile` last to get this cycle. The iterations stop when the lack of fit no longer changes. `MCRALS` can
also start from spectra instead of profiles; it always needs a guess of
:math:`k` for the model step.

How they differ
~~~~~~~~~~~~~~~

The model step of `MCRALS` fits :math:`C_{ls}`, not :math:`X`. Take the
case without constraints on the concentrations, with the default
``solver_C="lstsq"``, so that :math:`C_{ls}` is the least-squares solution for
the current spectra :math:`S`. Fitting the model to :math:`X` would mean
minimizing :math:`\lVert X - C(k) S^T \rVert^2`, where
:math:`\lVert A \rVert^2` is the sum of the squared entries of :math:`A`.
This lack of fit splits into two terms:

.. math::

   \lVert X - C(k) S^T \rVert^2 = \lVert (C_{ls} - C(k))\, S^T \rVert^2
   + \lVert X - C_{ls} S^T \rVert^2

The second term does not depend on :math:`k`. Fitting :math:`X` thus weighs
each error on a profile by its spectrum: it costs more for a strongly
absorbing species than for a weak absorber. The model step minimizes
:math:`\lVert C_{ls} - C(k) \rVert^2` instead: it drops the spectra and
counts all concentration errors equally. `VarPro`, which fits :math:`X` at
every step, keeps this weighting.

On noise-free data from a correct model, both methods give the same
constants. With noise or model error, they stop at different constants, and
the hard-soft fit generally leaves a larger lack of fit of :math:`X`. On the
data of the two guides, the hard-soft fit run to convergence gives
:math:`k_2` = 0.0284 min⁻¹ instead of 0.0262 min⁻¹, with a lack of fit about
1.8 times larger. Started from the `VarPro` constants, the hard-soft
iterations move away from them.

A good fit is not a proof
-------------------------

A plausible physicochemical model that fits the data well does not prove
that its parameters are right. This holds for `VarPro` and for hard-soft
`MCRALS`, and for any model of the profiles, kinetic or not. Two checks are
needed.

First, look at the fitted spectra of the components. They must agree with
what is known of the species: non-negative absorbances, expected bands, a
measured reference spectrum. A clear violation can reject a solution, or
reveal a wrong model.

Second, look for other solutions. The fit is local and can stop at a local
minimum. Free spectra can also compensate some changes of the profiles.
Suppose another parameter set gives profiles that are linear combinations of
the first ones. New spectra then reproduce exactly the same data, and the
data cannot choose.

Such ambiguities take two forms. Some are isolated solutions with the same
fit. For ``A -> B -> C`` starting from pure A, exchanging :math:`k_1` and
:math:`k_2` gives one: this is the slow-fast ambiguity shown in the
:doc:`VarPro guide <varpro>`. Fits from other starts reveal such solutions.
Others are continuous families. For ``A <=> B -> C`` starting from pure A,
the data determine only the two observed time constants, and infinitely many
rate-constant triplets give the same fit :cite:p:`schroder:2016`. `VarPro`
reports ``jacobian_condition``, which stays small for isolated solutions. A
large value flags a family, but a small value does not exclude one. The
Jacobian is a finite difference of the profiles, and integration errors can
hide a family. With `ActionMassKinetics`, this happens at the default
accuracy and still at ``rtol=1e-8``. Integrate with ``rtol=1e-10`` and
``atol=1e-12`` or tighter before reading it, and compare it only between fits
with the same settings. Refits from other starts that reach the same fit with
different constants also reveal a family.

Known constraints on the spectra can lift an ambiguity. In the
:doc:`VarPro guide <varpro>`, non-negative absorbances reject the exchanged
pair; a known spectrum of B would also decide. Hard-soft `MCRALS` can impose
such constraints during the fit. The parameter covariance is not computed
yet, so `VarPro` gives no uncertainty on the parameters.

Some spectra can also be undetermined, when profiles are linearly dependent
or when masking leaves a channel with fewer observations than components.
`VarPro` reports these cases in its diagnostics and sets those spectra to
zero.

Which method to use
-------------------

Use `VarPro` when every profile has a model. Constraints on the
concentrations, such as non-negativity or closure, do not favor `MCRALS`: a
closed reaction scheme already satisfies them. Hard-soft `MCRALS` remains the
method of choice in two cases:

* some profiles have no model, for example a drifting baseline or a species
  whose kinetics is unknown, and must be resolved softly;
* the spectra fitted by `VarPro` contradict what is known of them, for
  example a species absorbs where it should not, or a measured spectrum is
  not recovered. `MCRALS` can impose such constraints on the spectra;
  `VarPro` currently cannot.

The `VarPro` spectra may already satisfy the known constraints, as in the
:doc:`VarPro guide <varpro>`. The constraints would then not act, and
`VarPro` is the better choice. A clear violation can also mean that the model is wrong,
for example a missing species or reaction: constraints on the spectra would
then hide the error rather than correct it.
