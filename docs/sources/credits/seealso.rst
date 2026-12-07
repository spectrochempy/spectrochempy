.. _see_also:

See also
========

The projects below cover different parts of a spectroscopic workflow:
working with instrumental data, processing spectra, building chemometric
models, or exploring results through graphical interfaces. Follow the project
links for documentation and the citations for their published descriptions.
This selection is not exhaustive.

Spectroscopy frameworks and tools
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Project
     - What to explore
   * - `HyperSpy <https://hyperspy.org/>`__
     - Multidimensional signals with calibrated navigation and signal axes,
       metadata, visualization, modelling and decomposition
       :cite:p:`delapena:2026`.
   * - `ASpecD <https://docs.aspecd.de/>`__
     - Spectroscopic data processing with structured histories and
       executable recipes :cite:p:`popp:2022`.
   * - `RamanSPy <https://ramanspy.readthedocs.io/en/stable/>`__
     - Raman data containers, preprocessing and analysis workflows
       :cite:p:`georgiev:2024`.
   * - `Rampy <https://rampy.readthedocs.io/en/latest/>`__
     - Processing Raman, infrared and X-ray absorption spectra
       :cite:p:`lelosq:2018`.
   * - `nmrglue <https://www.nmrglue.com/>`__
     - Reading, processing and analysing multidimensional NMR data
       :cite:p:`helmus:2013`.
   * - `nmrglue-ng <https://nmrglue-ng.readthedocs.io/stable/>`__
     - Our maintained fork of nmrglue
       (`source code <https://github.com/spectrochempy/nmrglue-ng>`__), used by
       the optional :doc:`NMR plugin </userguide/plugins/nmr>`.
       The Python import remains ``nmrglue``.
   * - `SPIKE <https://github.com/spike-project/spike>`__
     - Fourier-transform spectroscopy processing, including NMR and
       mass spectrometry :cite:p:`chiron:2016`.

Chemometric modelling
---------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Project
     - What to explore
   * - `pyMCR <https://pages.nist.gov/pyMCR/>`__
     - Multivariate curve resolution with alternating regression and
       configurable regressors and constraints :cite:p:`camp:2019`.
   * - `mdatools <https://mdatools.com/docs/>`__ (R)
     - Chemometric modelling, calibration and validation results through
       an R interface :cite:p:`kucheryavskiy:2020`.
   * - `chemotools <https://chemotools.org/>`__ (Python)
     - Spectral preprocessing components that compose with scikit-learn
       estimators and pipelines :cite:p:`lopez:2024`.

Graphical data analysis
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Project
     - What to explore
   * - `Orange <https://orange.biolab.si/>`__ with
       `Orange Spectroscopy <https://orange-spectroscopy.readthedocs.io/en/latest/>`__
     - Visual workflows for spectral processing and exploratory analysis
       :cite:p:`toplak:2017`.
   * - `Quasar <https://quasar.codes/>`__
     - An Orange-based distribution of analysis toolboxes with
       spectroscopy tools and visual workflows :cite:p:`toplak:2021`.
   * - `Chemometrics Web Apps <https://www.ltapuerj.com.br/cwa>`__
     - Guided R/Shiny applications for data handling, dimensionality
       reduction and exploratory analysis, and synthetic sampling for
       class balancing
       :cite:p:`darze:2022,darze:2023,siqueira:2026`.

.. _labeled-scientific-arrays:
.. _scientific-computing-foundations:
.. _machine-learning-and-tensor-methods:
.. _visualization:
.. _scientific-data-models:

Scientific Python and data models
---------------------------------

General-purpose tools also underpin or complement spectroscopic workflows:

- **Numerical computing and units:** `NumPy <https://numpy.org/>`__,
  `SciPy <https://scipy.org/>`__, `Matplotlib <https://matplotlib.org/>`__
  and `Pint <https://pint.readthedocs.io/>`__.
- **Labeled data:** `xarray <https://xarray.dev/>`__ for multidimensional
  arrays and `pandas <https://pandas.pydata.org/>`__ for tabular data.
- **Learning and tensor methods:** `scikit-learn <https://scikit-learn.org/>`__
  and `TensorLy <https://tensorly.org/>`__. TensorLy is used by the optional
  :doc:`tensor plugin </userguide/plugins/tensor>`.
- **Additional visualization tools:** `seaborn <https://seaborn.pydata.org/>`__,
  `Bokeh <https://bokeh.org/>`__ and `Plotly <https://plotly.com/python/>`__.
- **Scientific data models:**
  `CSDM (Core Scientific Dataset Model) <https://csdmpy.readthedocs.io/en/stable/>`__
  for multidimensional experimental data and their metadata.
