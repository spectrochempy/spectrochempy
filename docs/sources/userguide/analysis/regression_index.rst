.. _userguide.analysis.regression:

Regression and validation
=========================

Follow a regression workflow from fitting a PLS model to evaluating its
predictions. The guides use distinct examples and data splits; follow the
complete protocol of the page you choose when reproducing its results.

Choose a starting point
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your task
     - Guide
   * - Fit a PLS model, inspect its factors and predict a response
     - :doc:`PLS regression <pls>`
   * - Combine preprocessing and regression in a reusable sequence
     - :doc:`Analysis pipelines <pipeline>`
   * - Define folds and inspect cross-validation and held-out evaluation results
     - :doc:`Cross-validation <cross_validation>`

The pipeline guide explains how to fit learned preprocessing within a
training partition. The validation guide keeps fold predictions and evaluation
results available as structured objects with rich notebook displays.

Guides
------

.. toctree::
   :maxdepth: 1

   PLS regression <pls>
   Analysis pipelines <pipeline>
   Cross-validation and evaluation <cross_validation>

For other analysis methods, return to the
:doc:`method overview <index>`. For short executable workflows, browse the
:doc:`analysis gallery </gettingstarted/examples/gallery/auto_examples_analysis/index>`.
