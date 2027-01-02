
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

- ``scp.__citation__`` gives the BibTeX entry to cite SpectroChemPy, as in
  astropy. ``scp.cite`` now gives the full version number (for example 1.5.1
  rather than 1.5) (:pr:`2234`).

- ``scp.VarPro`` fits a hard model of the profiles with signed spectra,
  ``X ≈ C St``, by variable projection. A user function gives the profiles
  (for example concentrations from ``ActionMassKinetics``) from a few
  parameters. For each trial set of parameters, the spectra are the
  least-squares solution. The fit thus minimizes the residuals of ``X``
  itself, unlike the model step of hard-soft ``MCRALS``. Parameters follow
  the ``Optimize(model=callable)`` declarations, with optional logarithmic
  coordinates. Masked entries are left out. ``result`` reports the fitted
  parameters, ``C``, ``St``, the residuals and diagnostics; the parameter
  covariance is not computed yet (:pr:`2238`).


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)

- Creating a ``CoordSet`` no longer recurses through the coordinate lookup
  until a silently caught ``RecursionError``, and coordinate lookups and
  slicing no longer copy every stored coordinate. Creating, copying, slicing
  and doing arithmetic on datasets with coordinates is 2 to 3 times faster
  (:pr:`2231`).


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
