.. _userguide.analysis.fitting:

Fitting
========

Choose a fitting workflow for your data. The pages below cover linear
regression, composable one-dimensional models, historical scripts and the
existing multidimensional fitting routes.

For one-dimensional nonlinear fitting, start with the Python models guide.
It describes model composition, parameters and links, units, results and
uncertainties, as well as the explicit ``continuous-1`` script dialect.
The linear regression tutorial also documents historical COMMON scripts and
their existing conventions.

For multidimensional data, joint spectral and evolution models use
``Optimize(peaks=...)`` with a profile on each axis. Full-grid callbacks and
the qualified native profiles have their own parameter-coordinate contract,
including explicit logarithmic coordinates. These routes retain their
separate conventions; additive Python ``Model`` composition is currently 1D.

.. toctree::
   :maxdepth: 1

   Python models, parameters and constraints <python_models>
   Linear regression and historical scripts <fitting>
   Joint spectral and evolution models <global_fitting>
   ND parameters and log coordinates <nd_log_parameters>

The :doc:`analysis gallery </gettingstarted/examples/gallery/auto_examples_analysis/index>`
provides executable examples. For the returned estimator outputs, see
:doc:`the fit result reference </reference/fit_result>`.
