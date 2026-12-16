
:orphan:

What's New in Revision {{ revision }}
---------------------------------------------------------------------------------------

These are the changes in SpectroChemPy-{{ revision }}.
See :ref:`release` for a full changelog, including other versions of SpectroChemPy.

..
   Do not remove the ``revision`` marker. It will be replaced during doc building.
   Also do not delete the section titles.
   Add your list of changes between (Add here) and (section) comments
   keeping a blank line before and after this list.

.. section

New Features
~~~~~~~~~~~~
.. Add here new public features (do not delete this comment)

- In Jupyter, errors raised by SpectroChemPy now show the calling line and
  message. Run ``%tb`` in the next cell for the full traceback. Set
  ``scp.preferences.traceback_mode = "full"`` for detailed errors, or
  ``"compact"`` to shorten errors in scripts too. The default is ``"auto"`` (:pr:`2158`).

- Add ``stimulus_delay`` and ``spectrum_time_reference`` to ``PSD`` to set the
  origin of the demodulation phase at the onset of the stimulation (time from
  the stimulation to the first spectrum, and start, center or end of each
  acquisition window). Defaults keep the former behaviour (:pr:`2127`).


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)

- Uniform coordinates created with ``rounding=False`` retain their endpoints
  and spacing. Copy construction accepts an explicit rounding override (:pr:`2157`).

- ``LSTSQ`` and ``NNLS`` retain their training inputs after predicting or
  scoring new observations. Dataset predictions use the new observations'
  coordinates and the fitted target units (:pr:`2156`).

- Fix dimension labels when reducing a dataset without coordinates with
  ``min`` or ``max``. This also allows ``PCA(scaled=True)`` to fit such datasets (:pr:`2155`).

- Forward ``fft`` and ``zf_size`` report the requested and available lengths
  before modifying the input when the target is too short. Zero filling
  also accepts datasets without acquisition length metadata (:pr:`2158`).

- The MCR-ALS guide and API describe how closure rescales concentrations and
  how unimodality tolerance applies to neighbouring points (:pr:`2153`).

- The MCR-ALS API reference and examples show how to import constraints and
  which constraints can be applied during fitting (:pr:`2152`).

- The asymmetric Voigt script template selects the asymmetric profile. The
  fitting tutorial reports and plots the fitted NNLS model (:pr:`2151`).

- Signed contour plots draw a single zero level with ``start=0``. Overlaying
  2D datasets with ``ax=`` keeps both horizontal ranges visible unless the
  caller supplies ``xlim`` (:pr:`2150`).

- Regression coefficients from ``LSTSQ`` and ``NNLS`` retain the target unit or
  the inverse predictor unit when only one input has units. The history of a
  fitted dataset result identifies the estimator used (:pr:`2149`).

- File readers preserve I/O errors for explicit URLs and for failed downloads
  of missing test data. Errors identify the requested file, and batch reads
  warn about skipped files while retaining successful results (:pr:`2148`).

- Reading an infrared JCAMP-DX LINK file containing two spectra now keeps
  each title and acquisition date with its spectrum when sorting or re-exporting (:pr:`2147`).

- Unknown model configuration keywords now point to ``params()`` and suggest a
  parameter name when there is a single close match (:pr:`2142`).

- Allow partial optimizer options such as ``{"maxiter": 10}`` in
  ``ActionMassKinetics.fit_to_concentrations`` while preserving the default display setting (:pr:`2141`).

- Preserve numeric magnitudes, array shapes and units when saving and restoring
  configurable ``Quantity`` parameters, including nested containers. Restore
  legacy scalar strings for explicitly Quantity-typed traits without converting
  ordinary text (:pr:`2128`).

- ``read_omnic`` with ``allow_inconsistent_x=True`` now attaches the header
  metadata (``laser_frequency``, ``collection_length``, ``optical_velocity`` and
  the ``omnic_*`` experiment information) of each spectrum of an SPG file to
  that spectrum.
  When the compatible spectra of such a file are merged, the result keeps the
  file's ``name``, ``filename``, description, acquisition date and header
  metadata instead of the generic values of a multi-file concatenation
  (:pr:`2119`).


.. section

Dependency Updates
~~~~~~~~~~~~~~~~~~
.. Add here new dependency updates (do not delete this comment)


.. section

Breaking Changes
~~~~~~~~~~~~~~~~
.. Add here new breaking changes (do not delete this comment)


.. section

Deprecations
~~~~~~~~~~~~
.. Add here new deprecations (do not delete this comment)


.. section

Developer
~~~~~~~~~
.. Add here developer changes (do not delete this comment)

- Development release notes now include the cumulative release-candidate
  history for the current cycle, so hiding RC entries from the release list
  no longer hides their changes. After the final release, the next development
  version starts a fresh changelog (:pr:`2144`).

- DOC: Clarify initial profile shapes for MCR-ALS and illustrate them in the kinetic tutorial (:pr:`2143`).
