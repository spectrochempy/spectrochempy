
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

- ``savgol``, ``Filter(method="savgol")`` and ``SavGolTransformer`` accept
  ``polynomial_order`` and ``derivative_order``. Non-None values take
  precedence over ``order`` and ``deriv``, which remain supported (:pr:`2196`).

- ``Optimize`` accepts ``initial_params`` for Python model starting parameters;
  the existing ``params`` keyword remains supported (:pr:`2186`).

- ``LinearModel`` accepts an origin and optional axis and signal units for
  unit-aware linear fitting. The default origin remains zero (:pr:`2187`).

- Dataset plots identify Matplotlib warnings with the SpectroChemPy plotting
  method and show a contextual warning in Jupyter. The original warning
  remains available to Python warnings filters and capture (:pr:`2177`).
- Added ``Coord.to_string()`` to format coordinate values with a Python format
  specification while preserving their units (:pr:`2179`).
- Added ``NDDataset.to_string()`` to display dataset values with a Python
  format specification while preserving their stored precision (:pr:`2178`).
- Added ``integrate`` to integrate spectra at exact physical bounds while
  retaining dimensions such as pressure or time, including repeated
  coordinates. Its result exposes the area dataset, per-profile validity
  and optional standard uncertainty from a supplied noise level or a
  disjoint background (:pr:`2176`).
- Jupyter displays a single warning with the data origin and reason when an
  import keeps incompatible datasets separate. The warning also includes a
  plain-text representation (:pr:`2175`).
- ``scp.reporting.as_markdown()`` displays an existing Markdown report as
  rich notebook output while preserving its original text (:pr:`2173`).
- ``scp.constraints`` provides direct access to the MCR-ALS profile constraint
  classes also available from ``spectrochempy.analysis.constraints`` (:pr:`2163`).
- ``cross_validate`` runs its folds on plain arrays for ``PLSRegression`` and for
  pipelines ending in ``PLSRegression`` whose other steps are pipeline
  preprocessing transformers, including ``SavGolTransformer``,
  ``SpectralWindowTransformer``, ``LogTransformer``, ``NormalizeTransformer`` and
  the scaling transformers in their common configurations. On unmasked data a
  call is several times faster, about ten times for common pipelines. Leading
  steps that learn nothing from other spectra are applied once. Results are
  unchanged up to floating-point rounding; masked data, ``return_estimators=True`` and other configurations
  keep the dataset-based execution (:pr:`2140`).


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)

- Dataset arithmetic checks simple numeric last-axis grids in m, cm, mm, µm,
  and nm, their inverse units, or s, ms, µs, and ns. It compares scales within
  each family and supports converting wavelength to wavenumber and back. The
  difference must be strictly below 0.0015 in both units. Values must be finite
  and, for wavelength–wavenumber conversion, positive. For unsupported
  conversions, convert the coordinates explicitly to common units (:pr:`2197`).

- Native persistence and JSON serialization preserve UTC offsets and microseconds
  in datetime coordinate labels and metadata. Named time zones are restored as
  fixed offsets; previously readable legacy payloads remain readable (:pr:`2194`).

- Native bounded fitting validates free starting values before evaluating the model, including dry runs (:pr:`2193`).

- Adding datasets with and without units now reports the actual unit and explains
  how to assign or remove units deliberately (:pr:`2189`).

- Automatic vertical limits on logarithmic 1D plots now use positive finite
  values and multiplicative padding, avoiding non-positive limits for data
  spanning several orders of magnitude (:pr:`2179`).
- Importing datasets now propagates merge warnings that Python warning filters
  turn into exceptions, including when reading a list of files or directories
  (:pr:`2174`).
- Editors can complete ``scp.iris`` and ``scp.tensor`` with the corresponding
  typed plugins installed. The IRIS short analysis names also resolve on first use
  (:pr:`2171`).
- Editors can complete ``scp.carroucell.read`` and ``scp.perkinelmer.read``
  when the corresponding installed reader plugins provide type declarations
  (:pr:`2170`).
- Editors can complete ``scp.nmr`` when the installed NMR plugin supplies
  type declarations for that namespace (:pr:`2169`).
- The root API type stub declares existing lazy exports such as ``PCA``,
  ``Optimize`` and ``find_peaks`` for editor completion (:pr:`2167`).
- Root exports backed by ``NDDataset`` methods, such as ``scp.sort`` and
  ``scp.to_xarray``, now appear in editor completion with their method
  signatures (:pr:`2168`).

- The ``difference`` helper used in the JCAMP-DX guide returns ``NaN`` for the
  relative error when no pair contains two nonzero values. It still reports
  the maximum absolute error (:pr:`2172`).
- NumPy functions that require dimensionless or angular input now convert
  dataset values to the required scale before computing the result. For
  example, the logarithm of 50 percent now gives the same value as the
  logarithm of 0.5 (:pr:`2166`).
- ``dir(scp)`` lists public lazy exports such as ``PCA``, ``Optimize``, and
  ``find_peaks``, so they are discoverable through interactive tab completion
  without importing their modules or discovering plugins (:pr:`2165`).


.. section

Dependency Updates
~~~~~~~~~~~~~~~~~~
.. Add here new dependency updates (do not delete this comment)


.. section

Breaking Changes
~~~~~~~~~~~~~~~~
.. Add here new breaking changes (do not delete this comment)

- Assigning a different unit to an already unit-bearing dataset or coordinate
  now raises an error. Use ``to()`` or ``ito()`` to convert values. To relabel
  without conversion, first set ``units = None``, then assign the new unit.
  Constructing an object with an explicit compatible unit still relabels its
  inherited values; convert the source first to rescale them instead (:pr:`2184`).

- Compatible one-dimensional least-squares fitting now defaults to native
  bounds. Set ``bounds_mode="transform"`` to retain the historical policy.
  This supersedes release-candidate notes describing transform as the default
  (:pr:`2185`).

- ``Coord`` rejects complex values with a ``TypeError`` when it is created,
  assigned or produced by an operation. Complex coordinates were accepted
  silently, although ``Coord.is_complex`` always reports ``False`` and several
  functions rejected them later. Use their real or imaginary part instead.
  When loading a native file, coordinates stored with a complex dtype are
  converted to real if every imaginary part is exactly zero. For other complex
  coordinates, open the file in 1.5.0rc3, choose the appropriate component,
  and save a new file. Complex dataset values are preserved (:pr:`2160`).


.. section

Deprecations
~~~~~~~~~~~~
.. Add here new deprecations (do not delete this comment)


.. section

Developer
~~~~~~~~~
.. Add here developer changes (do not delete this comment)
