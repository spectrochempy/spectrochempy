.. _userguide.processing:

Processing
**********

Choose a processing step from the task below. Check each result against the
original data before combining steps: smoothing can distort narrow peaks,
and spike detection can flag real features.

Find a processing method
========================

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Your task
     - Start here
   * - Select a spectral or time region
     - :doc:`Slicing <slicing>`
   * - Scale, normalize or correct scatter
     - :doc:`Transformations <transformations>`
   * - Reduce noise along a spectrum
     - :doc:`Filtering and smoothing <smoothing>`
   * - Remove a background
     - :doc:`Baseline correction <baseline>` or
       :doc:`reweighted baseline methods <reweighted_baseline>`
   * - Reduce noise in a series or inspect spikes
     - :doc:`Denoising and spike removal <denoising>`
   * - Put spectra on compatible coordinates
     - :doc:`Alignment <alignment>`
   * - Process time-domain signals
     - :doc:`Apodization <apodization>`, :doc:`Fourier transforms <fourier>`
       and :doc:`interferograms <interferogram>`

For short worked examples, browse the
:doc:`processing gallery </gettingstarted/examples/gallery/auto_examples_processing/index>`.
For preprocessing learned from training data, see the
:doc:`Pipeline guide </userguide/analysis/pipeline>` before applying it to test data.

Processing guides
=================

.. seealso::

   :doc:`Executable processing examples </gettingstarted/examples/gallery/auto_examples_processing/index>`,
   :class:`~spectrochempy.Filter`, and :class:`~spectrochempy.Baseline`.
   NMR-specific workflows may require the
   :doc:`optional NMR plugin </userguide/plugins/nmr>`.

.. toctree::
   :maxdepth: 3

   slicing
   transformations
   math_operations
   smoothing
   baseline
   reweighted_baseline
   denoising
   wavelet_denoising
   modulation_excitation
   modulation_raman
   apodization
   td_baseline
   fourier
   NMR processing in 1D <https://www.spectrochempy.fr/projects/nmr/latest/userguide/processing_1d.html>
   NMR processing in 2D <https://www.spectrochempy.fr/projects/nmr/latest/userguide/processing_2d.html>
   interferogram
   alignment
