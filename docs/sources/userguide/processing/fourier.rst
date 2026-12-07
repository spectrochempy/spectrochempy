Fourier transformation
======================

Transform a sampled signal only after checking its coordinate calibration,
sampling and domain. A physical frequency or wavenumber scale depends on
that information; a plot in sample positions alone does not establish a
calibrated spectral axis.

Choose a workflow
-----------------

* **FTIR interferograms:** follow :doc:`interferogram` for the real-valued
  interferogram path, optical path calibration and comparison with instrument
  software. The result is a single-beam intensity spectrum; obtaining
  absorbance also needs an appropriate background/reference measurement.
* **NMR data:** follow the plugin's
  `1D processing guide <https://www.spectrochempy.fr/projects/nmr/latest/userguide/processing_1d.html>`_
  and `2D processing guide <https://www.spectrochempy.fr/projects/nmr/latest/userguide/processing_2d.html>`_
  to handle acquisition encoding and processing conventions.

Core operations
---------------

The core provides :func:`~spectrochempy.fft` and :func:`~spectrochempy.ifft`.
Specify one processing dimension, for example ``dim="x"``; process several
axes in explicit steps when required. An inverse transform is not available
for every real-valued forward path: check the API rather than assuming an
FTIR spectrum can be inverted through the same workflow.

Apply :doc:`time-domain offset correction <td_baseline>` and any chosen
:doc:`apodization` before the transform. Zero filling samples the Fourier
representation more densely without adding measured resolution.

For complex spectra, phase correction has been a separate step since
SpectroChemPy 1.2.1: use :func:`~spectrochempy.pk` after the FFT when needed.
The FTIR interferogram path already includes its own Mertz phase correction;
it is a distinct workflow from phasing a complex NMR spectrum.
