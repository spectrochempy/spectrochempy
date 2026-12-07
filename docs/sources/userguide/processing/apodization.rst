Apodization
===========

Choose a window before the Fourier transform when you need to change the
truncation behaviour of a time-domain signal or an FTIR interferogram.
Windowing changes the measured amplitudes and can broaden spectral features;
compare the result with an unwindowed transform before interpreting peak
heights, widths or areas.

Choose a workflow
-----------------

* **FTIR interferograms:** follow :doc:`interferogram` for a Hamming
  (Happ–Genzel) comparison on the same zero-filled grid.
* **NMR FIDs:** use the plugin's
  `apodization examples <https://www.spectrochempy.fr/projects/nmr/latest/examples/gallery/apodization/index.html>`_
  and `1D processing guide <https://www.spectrochempy.fr/projects/nmr/latest/userguide/processing_1d.html>`_
  for acquisition-aware processing.

Core operations
---------------

The core supplies exponential (:func:`~spectrochempy.em`),
Gaussian (:func:`~spectrochempy.gm`), sine-bell
(:func:`~spectrochempy.sp`) and Hamming (:func:`~spectrochempy.hamming`)
windows. Select the processing dimension explicitly with ``dim="x"`` when
working with a series. Check each API's parameter units and defaults;
window parameters are not interchangeable between families.

These operations return a new dataset by default. Keep the original
measurement for comparison, then apply :doc:`fourier` to the chosen result.
Zero filling changes the density of the Fourier grid; it does not recover
resolution lost to a shorter measurement or to windowing.
