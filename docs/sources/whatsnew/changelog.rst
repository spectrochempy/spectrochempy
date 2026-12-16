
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


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)


.. section

Dependency Updates
~~~~~~~~~~~~~~~~~~
.. Add here new dependency updates (do not delete this comment)


.. section

Breaking Changes
~~~~~~~~~~~~~~~~
.. Add here new breaking changes (do not delete this comment)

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
