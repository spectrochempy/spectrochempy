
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

- Search the versioned gallery catalog (``gallery.json``) by topic, method or
  plugin and download the corresponding notebooks directly (:pr:`2138`).

- Add ``copy=True`` to dataset writers to preserve the source dataset while
  returning the written path. Native writes retain their existing defaults
  when this option is omitted (:pr:`2131`).

- Add ``compare_smoothing`` and ``SmoothingComparison`` for named filter trials,
  retained spectra, reference-based metrics with units, explicit measurement
  windows and native notebook tables. Selection does not rerun filtering or
  infer a best method (:pr:`2130`).

- Display individual calculated peak-characterization rows and named fitted
  parameter estimates directly in notebooks. Preserve dictionary records,
  full-precision values, declared units and uncertainty status codes
  (:pr:`2129`).

- Add ``complex_gaussian``, ``complex_voigt`` and ``complex_pseudovoigt``
  helpers with continuous absorption/dispersion conventions, explicit units
  and widths, signed height or area, and copied coordinates and masks.
  Preserve the existing real kernels and pure limits; document the shared
  dispersion sign and Gaussian area-fraction convention. Preserve representable
  dispersion across extreme scale changes, including near-center Lorentzians
  (:pr:`2126`).

- Add ``complex_lorentzian`` with continuous absorption height/area, explicit
  dispersion sign and the existing profile unit, coordinate and mask contract
  (:pr:`2124`).

- Show peak characterization results as native notebook and console tables,
  with units and readable width availability while preserving numerical records
  (:pr:`2122`).

- Added ``integrate_regions`` and ``RegionIntegrationResults`` for integrating
  named physical windows into a native notebook table with independent column
  units, explicit numerical status, optional peak annotations and provenance.
  No Pandas dependency is required (:pr:`2120`).


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)

* Preserve the requested PCA component selection across successive fits and
  cloning. ``get_params()["n_components"]`` and ``result.parameters`` retain
  the requested integer, variance threshold, ``None`` or ``"mle"``;
  ``pca.n_components`` and ``result.diagnostics["n_components"]`` report the
  retained count. Explicit reconfiguration between fits is respected
  (:pr:`2137`).

- Respect explicit ``overwrite`` in ``save_as`` and enforce native
  ``overwrite=False`` at file creation, including concurrent creation of the
  destination. Preserve legacy save defaults and clean native staging files
  (:pr:`2131`).

- Keep absolute phase targets in dataset metadata so successive ``pk()``
  calls, including after saving and reloading, apply only the required
  correction. Repeating the same linear phase target no longer adds phase.
  (:pr:`2125`).

- Compare scikit-learn versions numerically in PLS compatibility checks,
  preserving inverse transformation with scikit-learn 1.10 and later (:pr:`2120`).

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
