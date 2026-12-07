Import IR Data
==============

This tutorial demonstrates how to import infrared spectroscopy data in
SpectroChemPy.

.. code:: ipython3

    import spectrochempy as scp


Supported IR File Formats
-------------------------

SpectroChemPy supports these IR-specific formats:

.. list-table::
   :header-rows: 1
   :widths: 15 30 55

   * - Format
     - Explicit reader
     - Typical files
   * - OMNIC
     - ``scp.omnic.read(...)``
     - Thermo Scientific spectra and groups (``.spa``, ``.spg``)
   * - OPUS
     - ``scp.opus.read(...)``
     - Bruker OPUS (``.0``, ``.0000``, ...)
   * - JCAMP-DX
     - ``scp.jcamp.read(...)``
     - Supported infrared exchange files (``.jdx``, ``.dx``)

Use ``scp.read(...)`` for automatic format detection. Existing top-level reader
aliases remain available; the tutorials use explicit namespaces consistently.


Detailed Tutorials
-------------------

.. toctree::
   :maxdepth: 3

   importOMNIC
   importOPUS
   importJCAMPDX
