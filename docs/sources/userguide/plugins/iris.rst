.. _iris-plugin:

===========
IRIS plugin
===========

Introduction
============

The ``spectrochempy-iris`` plugin provides 2D-IRIS analysis tools for
spectroscopic adsorption and diffusion studies.

Installation
============

Install it with:

.. code-block:: bash

    python -m pip install "spectrochempy[iris]"

Recommended API
===============

Use package-level classes from ``scp.iris`` and dataset-bound helpers from
``dataset.iris``:

.. code-block:: python

    import spectrochempy as scp

    analysis = scp.iris.IRIS()
    kernel = dataset.iris.kernel_matrix(kernel_type="langmuir")
    _ = analysis.fit(dataset, kernel)

    analysis.result  # Rich summary in a notebook.

    distribution = analysis.result.f
    residual_sum_squares = analysis.result.RSS

Compatibility aliases
=====================

The compatibility alias ``scp.IRIS`` remains available for older scripts, but
new documentation and examples should prefer ``scp.iris.IRIS``.

The existing direct accessors, such as ``analysis.f``, ``analysis.K``,
``analysis.RSS``, and ``analysis.SM``, remain supported.

API Reference
=============

The generated public API page for the IRIS plugin is listed in
:doc:`/reference/plugins`. See :class:`spectrochempy.iris.IRIS`.

Examples
========

See the :doc:`IRIS tutorial </userguide/analysis/iris>` for a complete CO
adsorption analysis, including regularization selection and interpretation.

Limitations
===========

Currently, this user-facing page focuses on the main IRIS estimator and the
most common dataset-bound IRIS helper workflow.
