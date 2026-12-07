Time-domain offset correction
=============================

Use :func:`~spectrochempy.dc` to subtract a constant estimated from the end
of a time-domain signal. Its ``len`` argument is a fraction of the selected
dimension; the default ``len=0.25`` uses the final quarter. Choose that
fraction only after inspecting the tail: a remaining signal there biases
the offset estimate.

The operation returns a new dataset by default. Specify the processing
dimension with ``dim="x"`` and retain the original measurement to assess
the change. This operation does not replace a frequency-domain
:doc:`baseline correction <baseline>` or remove a varying background.

Choose a workflow
-----------------

* **FTIR interferograms:** see the executed :doc:`interferogram` guide for
  offset correction followed by zero filling and FFT.
* **NMR FIDs:** follow the plugin's
  `processing guide <https://www.spectrochempy.fr/projects/nmr/latest/userguide/processing_1d.html>`_
  and `FID preparation API <https://www.spectrochempy.fr/projects/nmr/latest/reference/generated/spectrochempy_nmr.Experiment.html#spectrochempy_nmr.Experiment.prepare_fid>`_
  for acquisition-aware preparation.
