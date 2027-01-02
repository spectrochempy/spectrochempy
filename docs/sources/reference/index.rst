.. _api_reference:

.. currentmodule:: spectrochempy

####################
Public API reference
####################

Browse the public objects by task. For a shorter overview, use :doc:`navigation`;
optional packages have their own :doc:`plugin reference <plugins>`.
The tables link to signatures, parameters and results. Dataset methods may
share the reference of their corresponding function; aliases and constants
are not all separate entries in this catalog.

.. _table-of-contents:

.. contents:: Browse by task
   :local:
   :depth: 1


.. _api-data:

***************************
Data, coordinates and units
***************************

Start with the :doc:`dataset guide </userguide/objects/dataset/dataset>` for dimensions, coordinates, units and masks.


Loading the API
===============

.. ipython:: python

    import spectrochempy as scp

    dataset = scp.NDDataset([1.0, 2.0, 3.0])

Use the ``scp`` prefix to keep public names separate from notebook variables.



The NDDataset Object
====================

The `NDDataset` is the main object use by `SpectroChemPy` .

Like `numpy.ndarray`s, `NDDataset` have the capability to be sliced, sorted and subject to mathematical operations.

But, in addition, `NDDataset` may have units, can be masked and each dimension can also have coordinates with units.
This make `NDDataset` aware of unit compatibility, *e.g.,*, for binary operation such as additions or subtraction or
during the application of mathematical operations. In addition or in replacement of numerical data for coordinates,
NDDataset can also have labeled coordinates where labels can be different kinds of objects (strings, datetime, numpy
nd.ndarray or other NDDatasets, etc...).

This offers a lot of flexibility in using NDDatasets that, we hope, will be useful for applications. See the
:ref:`user_guide` for more information about such possible applications.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    NDDataset

Some processing methods are documented under the corresponding public function
rather than in the generated class summary. For example, ``dataset.savgol(...)`` uses the
operation documented under :func:`savgol`; consult that function's reference
for its parameters.

Formatting array values
-----------------------

Use :meth:`NDDataset.to_string` or :meth:`Coord.to_string` to print values
with a Python format specification. For example, after fitting an SVD model::

    print("Explained variance:", svd.ev_ratio[:6].to_string(".3f"))
    print("Cumulated:", svd.ev_cum[:6].to_string(".3f"))

The ``.3f`` specification displays three decimal places, so small nonzero
values can appear as ``0.000``. Use ``.3g`` for up to three significant digits
or ``.3e`` for scientific notation with three decimal places. The method
returns text and leaves the array unchanged. For example, format detected peak
positions directly from their coordinate::

    peak_positions = scp.Coord(
        [2222.567, 2191.912], units="cm^-1", rounding=False
    )
    print("Peak positions / cm-1:", peak_positions.to_string(".1f"))

To display the same formatted values as rich output in a notebook,
embed the text in Markdown and pass it to :func:`reporting.as_markdown`::

    values = svd.ev_ratio[:6].to_string(".3f")
    scp.reporting.as_markdown(f"**Explained variance:** `{values}`")

``as_markdown()`` displays the Markdown supplied to it. For a scientific
report with dataset dimensions, coordinates and history, use
:meth:`NDDataset.to_markdown_report`.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    NDDataset.to_string
    Coord.to_string


Coordinates-related objects
===========================

`NDDataset` in `SpectroChemPy` in contrast to numpy nd-arrays can have coordinates for each dimension.
The individual coordinates are represented by a specific object: `Coord`.
All coordinates of a `NDDataset` are grouped in a particular object: `CoordSet`.

Use :meth:`Coord.to_string` to format numeric coordinate values while
preserving their units.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Coord
    CoordSet


Creating NDDataset
==================

Use ``NDDataset.random()`` to create a dataset of uniformly distributed
random samples:

.. ipython:: python

    X = scp.NDDataset.random((4, 4), seed=42)

If the values already come from NumPy, pass the array to the
``NDDataset`` constructor:

.. ipython:: python

    import numpy as np
    values = np.arange(16).reshape(4, 4)
    nd = scp.NDDataset(values)


(see the :ref:`user_guide` for a large set of examples on how to use this constructor.)

Many SpectroChemPy methods mimic `numpy` equivalent, but output a `NDDataset` object.


Basic creation methods
======================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    empty
    zeros
    ones
    full
    empty_like
    zeros_like
    ones_like
    full_like
    eye
    identity
    random
    normal
    diag


Creation from existing data
===========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    fromfunction
    fromiter


Creation from numerical ranges
==============================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    arange
    linspace
    logspace
    geomspace


Select data in a NDDataset
==========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    take


Transpose-like operations
=========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    transpose
    swapdims


Changing number of dimensions
=============================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    squeeze


Changing type
=============

.. autosummary::
    :nosignatures:
    :toctree: generated/

     set_complex


Joining or splitting datasets
=============================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    concatenate
    stack


Indexing
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    diag
    diagonal
    take


Sorting
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    sort


Minimum and maximum
===================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    argmin
    argmax
    coordmin
    coordmax
    amin
    amax
    min
    max
    ptp


Clipping and rounding
=====================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    clip
    around
    round


Algebra
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    dot


Logic functions
===============

.. autosummary::
    :nosignatures:
    :toctree: generated/

    all
    any


Complex
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    conj
    conjugate
    abs
    absolute


Masks
=====

``MASKED`` and ``NOMASK`` are the public sentinels used to set and represent
dataset masks. ``MaskedArray`` and ``MaskedConstant`` retain their NumPy identities for
interoperability; routine workflows should keep data in `NDDataset`. See
:ref:`reference_units_masks` for their SpectroChemPy roles and verified examples.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    remove_masks


Units manipulation
==================

``ur`` is the unit registry configured by SpectroChemPy; ``Unit`` and ``Quantity`` use
that registry while retaining their Pint identities. ``DimensionalityError`` is the
original Pint exception class retained for interoperability. See
:ref:`reference_units_masks` for project-specific construction, conversion, mutation,
dimensionless-value, and error-handling guidance.

.. toctree::
   :hidden:

   units_and_masks

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Unit
    Quantity
    DimensionalityError
    to
    to_base_units
    to_reduced_units
    ito
    ito_base_units
    ito_reduced_units
    is_units_compatible


Mathematical operations
=======================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    mc
    ps


Statistical operations
======================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    mean
    average
    rms
    std
    sum
    cumsum
    var


.. _import-export:


.. _api-io:

*****************************
Reading, writing and projects
*****************************

See the :doc:`import and export guide </userguide/importexport/index>` for format selection and saving workflows.


Import a NDDataset from external source
=======================================

Reader functions may return either a single ``NDDataset`` or a list-like
``ScpObjectList`` when several datasets are discovered and not merged. In that
case, helper methods such as ``datasets.names``,
``datasets.select_largest(ndim=2)``, and ``datasets.select_by_name("spectra")``
make it easier to pick the dataset you want while staying in the public API.

The SOC readers ``read_soc``, ``read_ddr``, ``read_hdr`` and ``read_sdr`` are
kept as explicit public entry points. Their ``.ddr``, ``.hdr`` and ``.sdr``
files are SPA-compatible and share the private OMNIC SPA parser, but the SOC
readers preserve SOC provenance and their established multi-file defaults.

The :doc:`reader catalog </userguide/importexport/readers>` lists formats,
explicit readers and required plugins. With ``spectrochempy-nmr`` installed,
use `scp.nmr.read(...)
<{{ nmr_docs_url }}reference/generated/spectrochempy_nmr.read.html>`_ for NMR format detection.
The compatibility aliases `scp.read_topspin()
<{{ nmr_docs_url }}reference/generated/spectrochempy_nmr.read_topspin.html>`_
and `scp.read_agilent()
<{{ nmr_docs_url }}reference/generated/spectrochempy_nmr.read_agilent.html>`_
are documented in the plugin API. The ``read_perkinelmer`` alias
requires ``spectrochempy-perkinelmer``.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    load
    migrate_legacy_file
    read
    read_csv
    read_ddr
    read_dir
    read_hdr
    read_jcamp
    read_labspec
    read_omnic
    read_opus
    read_perkinelmer
    read_quadera
    read_sdr
    read_soc
    read_spa
    read_spc
    read_spg
    read_srs
    read_wire
    read_wdf
    read_mat
    read_matlab
    NDDataset.from_xarray
    NDDataset.from_netcdf
    load_iris
    download_nist_ir


Export a NDDataset
==================

To write a dataset while preserving its in-memory name, filename and contents,
use the optional ``copy=True`` flag::

    path = scp.write(dataset, "spectrum-copy.scp", copy=True, overwrite=False)

``dataset.write(...)`` accepts the same options. The result remains a file path.
By default, ``copy=False`` preserves the existing behavior: a successful native
write updates the dataset name and filename. ``save()`` and ``save_as()`` save
and update the current object, replacing an existing file by default;
``overwrite=False`` explicitly refuses replacement. Native no-overwrite writes
use exclusive creation, including when another writer creates the destination
after the preliminary check. This does not guarantee transactional output if
writing is interrupted.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    NDDataset.save
    NDDataset.save_as
    write
    write_csv
    write_jcamp
    write_mat
    write_matlab
    to_array
    NDDataset.to_coord
    NDDataset.to_markdown_report
    to_netcdf
    to_xarray


Scientific reporting
====================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    reporting.FigureReference
    reporting.as_markdown
    reporting.render_dataset_markdown


Project management
==================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Project


.. _api-plotting:

********
Plotting
********

See the :doc:`plotting guide </userguide/plotting/index>` for figure types and layout.


.. autosummary::
    :nosignatures:
    :toctree: generated/

    plot
    plot_1D
    plot_pen
    plot_scatter
    plot_scatter_pen
    plot_with_transposed
    plot_bar
    plot_2D
    plot_contour
    plot_contourf
    plot_image
    plot_lines
    plot_map
    plot_stack
    plot_3D
    plot_surface
    plot_waterfall
    plot_multiple
    multiplot
    multiplot_contour
    multiplot_contourf
    multiplot_lines
    multiplot_scatter
    multiplot_with_transposed
    subplots
    show
    close

.. autosummary::
    :nosignatures:
    :toctree: generated/

    plot_score
    plot_scree
    plot_compare
    plot_merit
    plot_baseline
    plot_parity


.. _processing:


.. _api-processing:

*******************
Spectral processing
*******************

See the :doc:`processing guide </userguide/processing/index>` for worked workflows.


Chemometric preprocessing
=========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    normalize
    center
    autoscale
    snv
    msc
    pareto_scale
    range_scale
    robust_scale
    log_transform
    CenterTransformer
    AutoscaleTransformer
    SNVTransformer
    NormalizeTransformer
    MSCTransformer
    ParetoScaleTransformer
    RangeScaleTransformer
    RobustScaleTransformer
    LogTransformer
    SpectralWindowTransformer
    SavGolTransformer


Baseline correction
===================

The :class:`Baseline` models ``arpls`` and ``aspls`` provide explicitly selected
reweighted corrections for finite real unmasked spectra on regular grids.
See :doc:`/userguide/processing/reweighted_baseline` for parameters and limits.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Baseline
    autosub
    get_baseline
    basc
    detrend
    asls
    snip


Fourier transform
=================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    fft
    ifft
    rfft
    irfft
    ht
    fsh
    fsh2


Phasing
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    pk
    pk_exp


Time-domain processing
======================




Offset correction
-----------------

.. autosummary::
    :nosignatures:
    :toctree: generated/

    dc


Zero-filling
------------

.. autosummary::
    :nosignatures:
    :toctree: generated/

    zf
    zf_auto
    zf_double
    zf_size


Rolling
-------

.. autosummary::
    :nosignatures:
    :toctree: generated/

    cs
    ls
    roll
    rs


Apodization
-----------

.. autosummary::
    :nosignatures:
    :toctree: generated/

    bartlett
    blackmanharris
    hamming
    general_hamming
    hann
    triang
    em
    gm
    sp
    sine
    qsin
    sinm


Smoothing, filtering, denoising
===============================

See :doc:`smoothing_comparison` for reference-based comparison metrics and limits.

.. toctree::
   :hidden:

   smoothing_comparison

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Filter
    compare_smoothing
    SmoothingComparison
    differentiate
    savgol
    smooth
    whittaker
    denoise
    despike


Alignment, interpolation
========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    align
    interpolate


.. _utilities:


.. _api-fitting:

******************************
Peaks, integration and fitting
******************************

Start with the :doc:`fitting guide </userguide/analysis/fitting_index>`. Sampled profile functions and composable models serve different roles; the model classes and parameter declarations are listed with :class:`Optimize`.


Find peaks
==========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    find_peaks
    PeakFindingResult
    PeakTable
    characterize_peaks_1d
    characterize_peaks_2d
    PeakCharacterizationResult


.. _sums-integral-difference:


Integration
===========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    integrate
    trapezoid
    simpson
    integrate_region
    integrate_regions
    RegionIntegrationResults
    RegionIntegrationResult

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: autosummary/result-class.rst

    IntegrationResult


Lineshape models
================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    polynomial
    gaussian
    gaussianmodel
    lorentzian
    complex_lorentzian
    complex_gaussian
    complex_voigt
    complex_pseudovoigt
    lorentzianmodel
    pseudovoigt
    pseudovoigtmodel
    voigt
    voigtmodel
    asymmetricvoigt
    asymmetricvoigtmodel
    sigmoid
    sigmoidmodel
    polynomialbaseline
    simulate_peaks


Non-linear optimization and curve fit
=====================================

For continuous versioned scripts and the read-only ``Optimize.initial_script``
property, see :ref:`continuous_script_models`.

For complete callable unit contracts and parameter metadata, see
:ref:`python_model_units`.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Optimize
    Model
    GaussianModel
    LorentzianModel
    PseudoVoigtModel
    VoigtModel
    LinearModel
    ConstantModel
    PolynomialModel
    SigmoidModel
    Parameter
    Parameters

The returned fit result and its named Python 1D estimates are documented in
:doc:`fit_result`.

.. toctree::
    :hidden:

    fit_result


Segmentation
============

.. autosummary::
    :nosignatures:
    :toctree: generated/

    segment_regions


Kinetics
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    ActionMassKinetics
    PFR


.. _analysis:


.. _api-multivariate:

**************************************
Multivariate analysis and correlations
**************************************

See the :doc:`analysis guide </userguide/analysis/index>` for method selection and scientific examples. Result containers are listed with the operation that produces them.


Singular value decomposition and Principal component analysis
=============================================================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    PCA
    SVD


Evolving factor analysis
========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    EFA


SIMPLe to use Interactive Self-modeling Mixture Analysis
========================================================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    SIMPLISMA


Multivariate Curve Resolution - Alternating Least Squares
=========================================================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    MCRALS


MCRALS Constraints
==================

Use ``scp.constraints`` to find the MCR-ALS profile constraint classes.
Pass a list of instances to :class:`MCRALS` to apply prior knowledge during
the fit. For example, to require non-negative concentrations and spectra::

    import spectrochempy as scp
    constraints = scp.constraints
    model = scp.MCRALS(constraints=[
        constraints.NonNegative("C"),
        constraints.NonNegative("St"),
    ])

``NonNegative``, ``Unimodal`` and ``ModelProfile`` support concentrations
(``"C"``) and spectra (``"St"``). ``Closure`` and ``Monotonic`` apply to
concentrations. For vertically augmented data, ``ComponentPresence`` and
``Trilinear`` constrain concentration profiles across blocks.
The same classes are available from ``spectrochempy.analysis.constraints``.
See the :doc:`MCR-ALS tutorial </userguide/analysis/mcr_als>` for worked examples.
For bounds, fixed values and linked parameters in ``Optimize``, see
the :doc:`Python fitting models guide </userguide/analysis/python_models>`.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    analysis.constraints.Constraint
    analysis.constraints.Closure
    analysis.constraints.ComponentPresence
    analysis.constraints.ModelProfile
    analysis.constraints.Monotonic
    analysis.constraints.NonNegative
    analysis.constraints.Trilinear
    analysis.constraints.Unimodal

The following classes validate their arguments at construction. If the
constraint list contains one of them, ``MCRALS.fit`` raises
``NotImplementedError``.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    analysis.constraints.FixedValues
    analysis.constraints.ReferenceProfile
    analysis.constraints.Selectivity
    analysis.constraints.ZeroRegion


Hard models fitted by variable projection
=========================================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    VarPro


Independent Component Analysis
==============================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    FastICA


Non-Negative Matrix Factorization
=================================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    NMF


Similarity between spectra
==========================

``cosine_similarity`` and ``vector_angle`` compare vectors taken from
datasets, such as spectra, profiles or whole cycles: every item against every
item, item by item, or each item against the next one. The cosine similarity
is also known as Tucker's congruence coefficient, and the angle as the
spectral angle mapper. For the Pearson correlation coefficient (as in
``numpy.corrcoef``), use ``cosine_similarity(..., centered=True)``.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    cosine_similarity
    vector_angle


Two-dimensional correlation spectroscopy
========================================

``correlation_spectroscopy`` calculates synchronous and asynchronous maps from a
two-dimensional spectral series. The perturbation coordinate must be real and
strictly monotonic. Unevenly spaced perturbation values, such as a missing
acquisition or variable pressure or temperature steps, are handled with the
trapezoidal weights of Noda (2003), without interpolation. A coordinate
classified as linear by ``Coord`` is treated as equally spaced; its
``sigdigits`` and ``linearize_below`` settings determine how near-linear source
coordinates are normalized. A default ``Coord`` uses ``linearize_below=0.1``;
set a stricter value when source deviations must be taken into account. The
asynchronous sign follows the perturbation order.

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: autosummary/result-class.rst

    Correlation2DResult

.. autosummary::
    :nosignatures:
    :toctree: generated/

    correlation_spectroscopy


Phase Sensitive Detection
=========================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    PSD
    PSDResult


.. _api-validation:

************************************
Pipelines, regression and validation
************************************

See the :doc:`Pipeline guide </userguide/analysis/pipeline>` for composition, evaluation and validation. Reusable preprocessing transformers are listed under :ref:`api-processing`.


Pipeline composition
====================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    Pipeline
    Pipeline.evaluate

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: autosummary/result-class.rst

    RegressionEvaluationResult


Linear regression
=================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    LSTSQ
    NNLS


Partial Least Square regression
===============================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    PLSRegression


Supervised cross-validation
===========================

``cross_validate`` evaluates one fixed PLS or PLS-ending Pipeline
configuration. It does not perform hyperparameter search or nested
cross-validation. ``KFold``, ``GroupKFold``, and ``LeaveOneOut`` are thin,
documented SpectroChemPy subclasses of the corresponding scikit-learn classes.
They reuse scikit-learn's partitioning algorithms to produce fold positions,
while ``cross_validate`` handles ``NDDataset`` alignment and ``sample_dim``,
fold-local estimator cloning and preprocessing, out-of-fold predictions, and
metrics. The original scikit-learn classes remain accepted explicitly.

``KFold`` partitions observations into folds, with optional shuffling and a
reproducible random seed. ``GroupKFold`` keeps each supplied group entirely in
calibration or validation within a fold. ``LeaveOneOut`` validates one
observation per fold. Calling a splitter's ``split`` method directly requires
an array-like input appropriate for scikit-learn; the splitter alone does not
interpret ``NDDataset`` dimensions or coordinates.

.. autosummary::
    :nosignatures:
    :toctree: generated/

    cross_validate
    KFold
    GroupKFold
    LeaveOneOut

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: autosummary/result-class.rst

    CrossValidationResult


.. _miscellaneous:


Function composition
====================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    pipe


.. _id1:


.. _api-utilities:

*******************
Technical utilities
*******************

Logging, diagnostics and filesystem helpers.


Logging
========

.. autosummary::
    :nosignatures:
    :toctree: generated/

    set_loglevel
    get_loglevel
    debug_
    info_
    warning_
    error_


Misc
====

.. autosummary::
    :nosignatures:
    :toctree: generated/

    show_versions


Citation
========

``cite`` gives a short text citation of SpectroChemPy and ``__citation__`` gives the
BibTeX entry, both for the installed version. See :ref:`citing`.


Multi-object files
==================

.. autosummary::
    :nosignatures:
    :toctree: generated/

    ScpObjectList


File
====

.. autosummary::
    :nosignatures:
    :toctree: generated/

    pathclean
