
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

- Add ``stimulus_delay`` and ``spectrum_time_reference`` to ``PSD`` to set the
  origin of the demodulation phase at the onset of the stimulation (time from
  the stimulation to the first spectrum, and start, center or end of each
  acquisition window). Defaults keep the former behaviour (:pr:`2127`).


.. section

Bug Fixes
~~~~~~~~~
.. Add here new bug fixes (do not delete this comment)

- Preserve numeric magnitudes, array shapes and units when saving and restoring
  configurable ``Quantity`` parameters, including nested containers. Restore
  legacy scalar strings for explicitly Quantity-typed traits without converting
  ordinary text (:pr:`2128`).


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
