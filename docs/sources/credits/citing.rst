.. _citing:

Citing SpectroChemPy
====================

When using SpectroChemPy for your own work, you are kindly requested to cite it this
way:

  Travert Arnaud, Fernandez Christian ({{ year }}). SpectroChemPy, a framework for processing,
  analyzing and modeling spectroscopic data for chemistry with Python (version {{ version }}).
  Zenodo, DOI: 10.5281/zenodo.3823841 URL: https://www.spectrochempy.fr

BibTeX entry::

  @software{SpectroChemPy_{{ year }},
        author = {Travert, Arnaud and Fernandez, Christian},
        license = {CECILL-B},
        month = {{ bibmonth }},
        publisher = {Zenodo},
        title = {SpectroChemPy, a framework for processing, analyzing and modeling
                spectroscopic data for chemistry with Python},
        url = {https://www.spectrochempy.fr},
        version = {{ bibversion }},
        doi = {10.5281/zenodo.3823841},
        year = {{ bibyear }}
  }

The same information is available from Python: ``scp.cite`` gives a short form of this citation and
``scp.__citation__`` gives the BibTeX entry for the installed version.
