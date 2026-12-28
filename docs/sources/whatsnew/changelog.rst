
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

- ``scp.cosine_similarity`` and ``scp.vector_angle`` compare vectors taken
  from datasets (spectra, profiles, or whole cycles with a tuple ``dim``):
  every item against every item, item by item between two datasets, each item
  against a single reference spectrum, or each item against the next one.
  They return the cosine (Tucker's congruence coefficient) or the angle
  (spectral angle mapper), optionally ignoring the sign (``absolute=True``),
  as a Pearson correlation (``centered=True``), or summarized as one value
  (``reduce``). Masked channels are excluded (:pr:`2224`).

- The ``Trilinear`` constraint of ``MCRALS`` accepts ``offset=True``: each
  block's concentration profile may then differ from the common shape by one
  additive constant per block and component, for example when an amplitude
  drift between blocks is referred to a common reference spectrum
  (:pr:`2220`).

- Native least-squares fitting supports an opt-in bounded restart after an
  all-zero Jacobian, with one shared evaluation budget for both fits and
  the restart-selection probes (:pr:`2206`).


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)

- Native fitting withholds local covariance when representable probes cannot
  resolve stable first-order parameter sensitivity (:pr:`2213`).

- Integer coordinate axes keep exact values through rounding, unsigned
  dtypes and zero filling: ``uint64`` values beyond 2**53 are preserved and
  padded coordinate extensions are computed exactly (:pr:`2211`).

- Copying, slicing, transposing, wrapping, or casting with ``astype()`` an
  ``NDDataset`` with an explicit real ``dtype`` (such as ``np.float32``,
  ``np.int32``, or ``np.longdouble``) now preserves that ``dtype`` instead of
  recasting to ``float64``, while subsequent assignments with a wider dtype
  promote rather than downcasting. As a user-visible consequence matching
  NumPy, same-dtype arithmetic (such as ``X * 2`` on a ``float32`` or
  ``int32`` dataset) now keeps that ``dtype`` instead of promoting to
  ``float64`` (:issue:`2225`).
