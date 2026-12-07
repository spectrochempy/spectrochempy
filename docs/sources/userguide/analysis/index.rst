.. _userguide.analysis:

Analysis
********

Choose an analysis method from the question you want to answer, then follow
its tutorial or a worked example. The
:doc:`analysis gallery </gettingstarted/examples/gallery/auto_examples_analysis/index>`
shows these methods on spectroscopic datasets.

Choose a workflow
=================

.. list-table::
   :header-rows: 1
   :widths: 32 23 45

   * - Your goal
     - Method
     - Start here
   * - Locate peaks and measure their positions or widths
     - Peak finding
     - :doc:`Peak finding <peak_finding>` and the
       :doc:`peak analysis workflow <peak_analysis_workflow>`
   * - Measure a signal over a selected region
     - Integration
     - :doc:`Peak and region integration <peak_integration>`
   * - Fit peak shapes or a model of spectral evolution
     - Curve fitting
     - :doc:`Choose a fitting workflow <fitting_index>`
   * - Explore the main sources of variation in a spectral series
     - PCA
     - :doc:`Principal component analysis <pca>`
   * - Predict measured properties from spectra
     - PLS regression
     - :doc:`PLS regression <pls>` and
       :doc:`cross-validation <cross_validation>`
   * - Resolve a mixture into spectral and concentration profiles
     - MCR-ALS
     - :doc:`Multivariate curve resolution <mcr_als>`
   * - Explore how the number of contributing factors changes along a series
     - EFA
     - :doc:`Initial-profile guide <initialization>` and the
       :doc:`evolving factor analysis example
       </gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_efa>`
   * - Estimate initial component profiles from a mixture
     - SIMPLISMA
     - :doc:`Initial-profile guide <initialization>` and the
       :doc:`SIMPLISMA example
       </gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_simplisma>`
   * - Separate components using statistical independence
     - FastICA
     - :doc:`Factorization guide <factorization>` and the
       :doc:`independent component analysis example
       </gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_fast_ica>`
   * - Factorize non-negative data into non-negative profiles
     - NMF
     - :doc:`Factorization guide <factorization>` and the
       :doc:`non-negative matrix factorization example
       </gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_nmf>`
   * - Compare spectral changes along an external perturbation
     - 2D correlation spectroscopy (2D-COS)
     - :doc:`2D-COS guide <correlation_2d>` and
       :doc:`IR activation series example
       </gettingstarted/examples/gallery/auto_examples_analysis/d_peak_analysis/plot_2d_cos_ir>`
   * - Recover an affinity distribution from adsorption spectra
     - IRIS (optional plugin)
     - :doc:`IRIS tutorial <iris>` and
       :doc:`plugin installation </userguide/plugins/iris>`

The methods answer different questions and make different assumptions about
the data. Use the linked pages to check preprocessing, parameter choices and
interpretation before applying an example to your own measurements.
For reusable sequences of processing and estimation steps, see
:doc:`analysis pipelines <pipeline>`.

.. seealso::

   The :doc:`API reference </reference/index>` lists the analysis classes and
   their parameters. :doc:`Plugin guides </userguide/plugins/index>` cover
   optional methods such as tensor decomposition and NMR workflows.

Tutorials
=========

.. toctree::
   :glob:
   :maxdepth: 2

   peak_finding
   peak_analysis_workflow
   peak_integration
   fitting_index
   Regression and validation <regression_index>
   pca
   factorization
   initialization
   correlation_2d
   mcr_index
   iris
