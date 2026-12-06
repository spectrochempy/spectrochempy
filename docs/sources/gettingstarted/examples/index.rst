.. _examples-gallery:
.. _examples-index:
.. _example-s-gallery:

========
Examples
========

Explore worked examples organized by task. Each example includes its code;
use the download links at the bottom of the page to obtain a notebook or a
standalone Python script. Plugin examples identify the optional package they
require.

For explanations of the methods and their parameters, follow the
:doc:`guides </userguide/index>`. If you are new to SpectroChemPy, start with
the :doc:`quickstart </gettingstarted/quickstart>`.

########################
Run a downloaded example
########################

Download the Python source from an example page and run it in an environment
with SpectroChemPy and any required plugins installed::

   python plot_example.py

The Core scripts end with ``scp.show()`` to keep figure windows open when run
directly with Python. This final display block is hidden on the gallery page;
figures appear automatically in the gallery and in Jupyter notebooks. A local
graphical backend is needed for figure windows. With a non-interactive backend
(for example on a server), save figures to files instead.

{% if include_gallery %}

###############
Find an example
###############

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your task
     - Browse examples
   * - Create datasets, read files or plot spectra
     - :doc:`Datasets, import and plotting <gallery/auto_examples_core/index>`
   * - Correct baselines, filter noise or transform signals
     - :doc:`Processing <gallery/auto_examples_processing/index>`
   * - Explore variation, resolve mixtures, fit or integrate peaks
     - :doc:`Analysis <gallery/auto_examples_analysis/index>`;
       :doc:`choose a method </userguide/analysis/index>` if you are unsure
       where to start
   * - Build a simulation or a model
     - :doc:`Modeling and simulation <gallery/auto_examples_simulation/index>`
   * - Work with an optional scientific method or instrument reader
     - :doc:`Plugins <gallery/auto_examples_plugins/index>` and
       :doc:`installation guides </userguide/plugins/index>`

##################
Browse the gallery
##################

* :ref:`Datasets and plotting <gallery-overview-core>`
* :ref:`Processing <gallery-overview-processing>`
* :ref:`Analysis <gallery-overview-analysis>`
* :ref:`Modeling and simulation <gallery-overview-simulation>`
* :ref:`Plugins <gallery-overview-plugins>`

.. toctree::
   :maxdepth: 2
   :titlesonly:
   :hidden:

   Datasets and plotting <gallery/auto_examples_core/index>
   Processing <gallery/auto_examples_processing/index>
   Analysis <gallery/auto_examples_analysis/index>
   Modeling and simulation <gallery/auto_examples_simulation/index>
   Plugins <gallery/auto_examples_plugins/index>

.. _gallery-overview-core:

.. include:: gallery/auto_examples_core/index.rst
   :start-after: .. gallery-overview-start
   :end-before: .. toctree::

.. _gallery-overview-processing:

.. include:: gallery/auto_examples_processing/index.rst
   :start-after: .. gallery-overview-start
   :end-before: .. toctree::

.. _gallery-overview-analysis:

.. include:: gallery/auto_examples_analysis/index.rst
   :start-after: .. gallery-overview-start
   :end-before: .. toctree::

.. _gallery-overview-simulation:

.. include:: gallery/auto_examples_simulation/index.rst
   :start-after: .. gallery-overview-start

.. _gallery-overview-plugins:

#######
Plugins
#######

.. include:: gallery/auto_examples_plugins/index.rst
   :start-after: .. gallery-overview-start
{% endif %}

.. _nmr-examples:

See the `full NMR gallery <https://www.spectrochempy.fr/projects/nmr/latest/examples_overview.html>`_.
