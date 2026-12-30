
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

- ``fft`` retains the precision of frequency bins. After a standard FFT of
  a time axis, ``ifft`` restores its original unit, origin and title
  (:pr:`2232`, :issue:`2222`, :issue:`2223`).

- Creating a ``CoordSet`` no longer recurses through the coordinate lookup
  until a silently caught ``RecursionError``, and coordinate lookups and
  slicing no longer copy every stored coordinate. Creating, copying, slicing
  and doing arithmetic on datasets with coordinates is 2 to 3 times faster
  (:pr:`2231`).

- Native fitting withholds local covariance when representable probes cannot
  resolve stable first-order parameter sensitivity (:pr:`2213`).

- Copying, slicing, transposing, wrapping, or casting with ``astype()`` an
  ``NDDataset`` with an explicit real ``dtype`` (such as ``np.float32``,
  ``np.int32``, or ``np.longdouble``) preserves that ``dtype``. Direct assignment
  to ``.data`` uses the explicit dtype, while derived operations such as
  arithmetic and concatenation follow NumPy's dtype promotion rules.
  Sequence assignments use the target precision, and in-place division of
  integer data uses the same precision as ordinary division. Complex reductions
  preserve the dtype and shape of their real results, and median filtering
  preserves large signed and unsigned integers. For 64-bit integer data,
  selecting a finite constant padding value whose integer part is out of
  range raises ``ValueError``. Modulus, power spectrum, and explicitly real
  diagonals of complex datasets preserve their real results and geometry.
  Modulus, power spectrum, and default Savitzky–Golay and median filtering
  use double precision for calculations on narrow dtypes.
  For example, ``X * 2`` on a ``float32`` or ``int32`` dataset keeps that dtype
  (:issue:`2225`, :pr:`2226`).

- For a signed integer dataset, ``X **= -1`` now raises ``ValueError``,
  consistent with NumPy and ``X ** -1``.
  The input values and dtype are preserved. Use ``X ** -1.0`` for
  floating-point reciprocals (:pr:`2226`).

- Integer coordinate axes keep exact values through rounding, unsigned
  dtypes and zero filling: ``uint64`` values beyond 2**53 are preserved and
  padded coordinate extensions are computed exactly (:pr:`2211`).

- The ``Trilinear`` constraint of ``MCRALS`` projects every selected block
  when ``blocks`` is given without ``ComponentPresence``. Previously, blocks
  whose index was not lower than the number of selected blocks were silently
  left out, so that, for example, ``blocks=[2, 3]`` constrained nothing
  (:pr:`2221`).

- Decimal rounding precision is calculated exactly for signed NumPy integers
  near powers of ten (:pr:`2219`).

- The next power of two is calculated exactly for positive integer inputs,
  including large NumPy integers (:pr:`2217`).

- Rounding precision calculations handle the minimum values of signed NumPy
  integer types without overflow (:pr:`2216`).

- Large signed integer coordinates with unequal spacings remain non-linear
  when a rounded floating-point grid coincides with their values. In-place
  edits to a regular signed integer axis retain exact spacing even when its
  intervals exceed the integer dtype (:pr:`2214`).

- Native fitting reports an unsuccessful step-size stop at an initial bound
  when a local inward probe finds a lower residual. An opt-in bounded restart
  can retry from a better point along that coordinate (:pr:`2212`).

- Native fitting scales its step-size tolerance for large offsets on bounded
  coordinates that cannot be recentered, avoiding premature stops in mixed
  fits with a free or semi-bounded companion (:pr:`2210`).

- Native fitting reports an unsuccessful stop when a local probe finds a
  lower residual along a zero Jacobian column. An opt-in bounded restart can
  retry from a better point along that coordinate (:pr:`2209`).

- ``Coord`` keeps signed integer coordinate values when the ``float64``
  linear grid cannot represent them exactly. Exactly uniform integer axes
  remain linear, while approximately uniform ones are no longer silently
  rewritten (:pr:`2208`).

- One-dimensional PLS predictions now keep the target observation dimension
  when the prediction input has no coordinate set, so univariate
  ``cross_validate`` and ``Pipeline.evaluate`` no longer reject the prediction
  geometry (:pr:`2207`).

- Native fitting now reports an unsuccessful stop when the Jacobian becomes
  entirely zero at an accepted step with a finite, nonzero residual. The
  result preserves the accepted point and the consumed evaluation budget
  (:pr:`2205`).

- Native fitting reports an unsuccessful stop when the initial Jacobian is
  entirely zero and the residual is nonzero, keeping the initial parameters
  and residual available for diagnosis (:pr:`2204`).

- Native fitting now reports success when the initial solver evaluation has
  an exactly zero residual, preserving the Jacobian for uncertainty diagnostics
  (:pr:`2203`).

- Native fitting keeps finite-difference probes local for bounded parameters
  with large offsets, improving fits on narrow and wide offset intervals
  (:pr:`2202`).

- The documentation version selector now shows the full documentation version
  next to the ``latest``, ``stable`` and ``prerelease`` channels. It keeps all
  visible release choices and shortens legacy version names to numeric labels
  (:pr:`2201`).

- ``spectrochempy-iris`` reports the named kernel in
  ``iris_analysis_report`` when available (:pr:`2200`).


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
