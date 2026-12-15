API
===

Choose a task to find the relevant objects, functions and result types.
Use ``import spectrochempy as scp`` in your scripts and notebooks.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Task
     - Reference
   * - :ref:`api-data`
     - Datasets, coordinates, units, masks, creation and array operations.
   * - :ref:`api-io`
     - Readers, writers, projects and scientific reports.
   * - :ref:`api-plotting`
     - Spectral plots, figures and layouts.
   * - :ref:`api-processing`
     - Baselines, filters, alignment, Fourier transforms and phase correction.
   * - :ref:`api-fitting`
     - Peak detection, integration, sampled profiles, models and fit results.
   * - :ref:`api-multivariate`
     - Decomposition, curve resolution, correlations and their results.
   * - :ref:`api-validation`
     - Pipelines, regression, evaluation and cross-validation.

The :doc:`complete catalog <index>` keeps the individual reference pages
together. Some dataset methods share their function's documentation, for
example ``dataset.savgol(...)`` and ``scp.savgol(dataset, ...)``.
See :ref:`api-utilities` for logging and technical helpers.

Optional packages have their own :doc:`plugin API reference <plugins>`.
For definitions, consult the :doc:`glossary`.

.. toctree::
   :maxdepth: 1

   Complete API catalog <index>
   Plugin API <plugins>
   Glossary <glossary>
