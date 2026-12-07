.. _tensor-plugin:

=============
Tensor plugin
=============

Introduction
============

The ``spectrochempy-tensor`` plugin provides tensor decomposition classes backed
by TensorLy. Keeping these algorithms in a plugin lets the core package remain
independent from tensor-specific dependencies while preserving integrated access
when the plugin is installed.

Installation
============

.. code-block:: bash

    python -m pip install "spectrochempy[tensor]"

or directly:

.. code-block:: bash

    pip install spectrochempy-tensor

Recommended API
===============

For an existing three-dimensional ``NDDataset``, use the package namespace
below. The complete walkthrough in the Examples section constructs the dataset
and explains its axis order before fitting.

.. code-block:: python

    import spectrochempy as scp

    model = scp.tensor.CP(n_components=2)
    _ = model.fit(dataset)
    factors = model.result.factors
    weights = model.result.weights
    model.result

Compatibility aliases
=====================

The historical ``scp.CP`` alias is kept as a deprecated compatibility path, but
new documentation and examples should use ``scp.tensor.CP``.

Direct accessors such as ``model.A``, ``model.B``, ``model.C``, and
``model.weights`` remain available.

API Reference
=============

The generated public API page for the Tensor plugin is listed in
:doc:`/reference/plugins`. See :class:`spectrochempy.tensor.CP`.

Examples
========

.. toctree::
   :maxdepth: 1

   Sample, time and spectral axes <tensor_workflow>

Limitations
===========

Tensor decomposition implementations live under
``spectrochempy_tensor.decompositions``. This page currently focuses on the
main CP/PARAFAC workflow exposed through ``scp.tensor.CP(...)``.
