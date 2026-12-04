.. _contributing_codebase:

=============================
Contributing to the code
=============================

.. contents:: Table of Contents:
   :local:

Code standards
--------------

During :ref:`Continuous Integration <contributing.ci>` testing, several
tools will be run to check your code for stylistic errors.
Generating any warnings will cause the test to fail.
Thus, good style is a requirement for submitting code to SpectroChemPy.

In addition, it is important that we
do not make sudden changes to the code that could have the potential to break
a lot of user code as a result, that is, we need it to be as *backwards compatible*
as possible to avoid mass breakages.

Prefer small, focused changes. If a patch affects public APIs, packaging,
release workflows, or broad test behavior, document the risk in the pull request
and keep unrelated cleanups for a separate change.

Some extra checks can be run by
``pre-commit`` - see :ref:`here <contributing.pre-commit>` for how to
run them.

.. _contributing.pre-commit:

Pre-commit
----------

We encourage you to use `pre-commit hooks <https://pre-commit.com/>`__
to automatically run checks such as ``ruff`` and ``codespell`` when you make a
git commit.
This can be done by installing ``pre-commit``:

    .. code-block:: bash

        pip install pre-commit


and then running:

    .. code-block:: bash

        pre-commit install


from the root of the spectrochempy repository. Now all of the styling checks will be
run each time you commit changes without your needing to run each one manually.
In addition, using ``pre-commit`` will also allow you to more easily
remain up to date with our code checks as they change.

If you want to run checks on all files before committing, you can run:

    .. code-block:: bash

        pre-commit run --all-files



Optional dependencies
---------------------

Optional dependencies (e.g., cantera, nmrglue, ...) should be imported with
the private helper
``spectrochempy.utils.optional.import_optional_dependency`` . This ensures a
consistent error message when the dependency is not met.

All methods using an optional dependency should include a test asserting that an
``ImportError`` is raised when the optional dependency is not found. This test
should be skipped if the library is present.

All optional dependencies should be documented in
:ref:`install_adds` and the minimum required version should be
set in the ``spectrochempy.utils.optional.VERSIONS`` dict.


.. _contributing.code-formatting:

Python (PEP8 / ruff)
~~~~~~~~~~~~~~~~~~~~

SpectroChemPy follows the `PEP8 <https://www.python.org/dev/peps/pep-0008/>`_ standard
and uses `ruff <https://docs.astral.sh/ruff/>`_ as an extremely fast Python linter and code formatter
to ensure consistent code format throughout the project. We encourage you to use :ref:`pre-commit <contributing.pre-commit>`.

:ref:`Continuous Integration <contributing.ci>` will run ruff and report any
stylistic errors in your code. Therefore, it is helpful before submitting code
to run the checks yourself::

    ruff check .
    ruff format .

to auto-format your code and fix any style issues. Additionally, many editors
have plugins that will apply ruff formatting as you edit files.

You can also check only the files that have changed compared to main::

    ruff check $(git diff upstream/master --name-only -- "*.py")
    ruff format $(git diff upstream/master --name-only -- "*.py")

If in the code, some part of the code should not be checked by ruff,
you can use the following comment::

    # ruff: skip

or on a line basis::

    # ruff: skip-line

You can also use the following comment to ignore a specific rule::

    # ruff: ignore=E501
    or
    # noqa: E501

Backwards compatibility
~~~~~~~~~~~~~~~~~~~~~~~

Please try to maintain backward compatibility. If you think breakage is required,
clearly state why as part of the pull request.  Also, be careful when changing method
signatures and add deprecation warnings where needed. Also, add the deprecated sphinx
directive to the deprecated functions or methods.

.. code-block:: python

    from spectrochempy.utils.decorators import deprecated

    @deprecated(replace="new_func", removed="0.8")
    def old_func():
        """Summary of the function.

        .. deprecated:: 1.1.0
           Use new_func instead.
        """

        new_func()


    def new_func():
        pass


You'll also need to

1. Write a new test that asserts a warning is issued when calling with the deprecated argument
2. Update all of spectrochempy existing tests and code to use the new argument.

.. _contributing.ci:

Testing with continuous integration
-----------------------------------

The spectrochempy test suite will run automatically on `GitHub Actions <https://github.com/features/actions/>`__,
once your pull request is submitted.

A pull-request will be considered for merging when you have an all 'green' build. If any tests are failing,
then you will get a red 'X', where you can click through to see the individual failed tests.

The Google Colab compatibility workflow uses the official Colab Docker image,
which is intentionally large and slow to pull. To keep ordinary pull requests
responsive, this workflow only runs automatically on a pull request when the
``needs-colab`` label is present. Maintainers should add this label when a
change may affect installation, optional dependencies, plugin discovery, or
Colab-specific user workflows. The workflow can also be started manually from
GitHub Actions with ``workflow_dispatch``.


.. _contributing.tdd:

Test-driven development/code writing
------------------------------------

SpectroChemPy strongly encourages contributors to embrace
`test-driven development (TDD) <https://en.wikipedia.org/wiki/Test-driven_development>`_.
This development process "relies on the repetition of a very short development cycle:
first the developer writes an (initially failing) automated test case that defines a desired
improvement or new function, then produces the minimum amount of code to pass that test."
So, before actually writing any code, you should write your tests.  Often the test can be
taken from the original GitHub issue.  However, it is always worth considering additional
use cases and writing corresponding tests.

Adding tests is one of the most common requests after code is pushed to spectrochempy.  Therefore,
it is worth getting in the habit of writing tests ahead of time so this is never an issue.

Like many packages, spectrochempy uses `pytest
<https://docs.pytest.org/en/latest/>`_ and the convenient
extensions in `numpy.testing
<https://numpy.org/doc/stable/reference/routines.testing.html>`_.


Writing tests
~~~~~~~~~~~~~

All tests should go into the ``tests`` directory.
This folder contains many current examples of tests, and we suggest looking to these for
inspiration.  If your test requires working with files or
network connectivity, follow the :ref:`test-suite guidance
<contributing.running-tests>` below.

The easiest way to verify that your code is correct is to
explicitly construct the result you expect, then compare the actual result to
the expected correct result.


Using ``pytest``
~~~~~~~~~~~~~~~~

Here is an example of a self-contained set of tests that illustrate multiple features that we like to use.

* functional style: tests are like ``test_*`` and *only* take arguments that are either fixtures or parameters
* ``pytest.mark`` can be used to set metadata on test functions, e.g. ``skip`` or ``xfail`` .
* using ``parametrize`` : allow testing of multiple cases
* to set a mark on a parameter, ``pytest.param(..., marks=...)`` syntax should be used
* ``fixture`` , code for object construction, on a per-test basis
* using bare ``assert`` for scalars and truth-testing
* ``assert_dataset_equal`` for spectrochempy object comparisons.
* the typical pattern of constructing an ``expected`` and comparing versus the ``result``

We would name this file ``test_ds.py`` and put in an appropriate place in the ``tests/test_dataset`` structure.

See files in ``tests`` directory.

.. code-block:: python
    :caption: Example test file

    import numpy as np
    import pytest
    import spectrochempy as scp
    from spectrochempy.utils.testing import assert_array_equal


    def test_nddataset_real_imag():

        na = np.array(
            [[1.0 + 2.0j, 2.0 + 0j], [1.3 + 2.0j, 2.0 + 0.5j], [1.0 + 4.2j, 2.0 + 3j]])
        nd = scp.NDDataset(na)
        # in the last dimension
        assert_array_equal(nd.real, na.real)
        assert_array_equal(nd.imag, na.imag)


    adata = (
        [],
        [None, 1.0],
        [np.nan, np.inf],
        [0, 1, 2],
        [0.0, 1.0, 3.0],
        [0.0 + 1j, 10.0 + 3.0j],
        [0.0 + 1j, np.nan + 3.0j],
    )


    @pytest.mark.parametrize("a", adata)
    def test_1D_NDDataset(a):
        # 1D
        for arr in [a, np.array(a)]:
            ds = scp.NDDataset(arr)
            assert ds.size == len(arr)
            assert ds.shape == (ds.size,)
            if ds.size == 0:
                assert ds.dtype is None
                assert ds.dims == []
            else:
                assert ds.dtype in [np.float64, np.complex128]
                assert ds.dims == ["x"]
            # force dtype
            ds = scp.NDDataset(arr, dtype=np.float32)
            if ds.size == 0:
                assert ds.dtype is None
            else:
                assert ds.dtype == np.float32
            assert ds.title == "<untitled>"
            assert ds.mask == scp.NOMASK
            assert ds.meta == {}
            assert ds.name.startswith("NDDataset")
            assert ds.author == get_user_and_node()
            assert ds.description == ""
            assert ds.history == []

A test run of this using yields:

.. code-block:: shell

   ============= test session starts ======================
   platform darwin -- Python 3.8.8, pytest-6.2.2, py-1.10.0, pluggy-0.13.1
   rootdir: spectrochempy, configfile: pytest.ini
   plugins: flake8-1.0.7, anyio-2.2.0, doctestplus-0.9.0
   collected 8 items

   tests/test_dataset/test_ds.py .......  [100%]

   =========== warnings summary ============================
   tests/test_dataset/test_ds.py::test_1D_NDDataset[a5]
   tests/test_dataset/test_ds.py::test_1D_NDDataset[a6]
   spectrochempy/core/dataset/ndcomplex.py:152: ComplexWarning: Casting complex values to real discards the imaginary part
    data = data.astype(np.dtype(self._dtype), copy=False)

   -- Docs: https://docs.pytest.org/en/stable/warnings.html
   ============ 8 passed, 2 warnings in 0.28s ==============


.. _contributing.running-tests:

Running the test suite
----------------------

The tests can then be run directly inside your Git clone by typing:

.. code-block:: bash

    pytest .

The test suite is exhaustive and takes several minutes to run.  Often it is
worth running only a subset of tests first around your changes before running the
entire suite.

When opening a pull request, prefer a small local test selection that matches
the edited area and let CI cover the full matrix across operating systems and
Python versions.

The easiest way to do this is with:

.. code-block:: bash

    pytest spectrochempy/path/to/test.py -k regex_matching_test_name

Or with one of the following constructs:

.. code-block:: bash

    pytest tests/[test-module].py
    pytest tests/[test-module].py::[TestClass]
    pytest tests/[test-module].py::[TestClass]::[test_method]

For more, see the `pytest <https://docs.pytest.org/en/latest/>`_ documentation.


Test state guards
-----------------

SpectroChemPy includes diagnostic test guards in ``tests/conftest.py`` to detect
state leaks during test execution. These guards can monitor:

- Environment variables (``os.environ`` changes)
- Matplotlib state (rcParams, figures, backend)
- SpectroChemPy preferences

**Important:** These guards are **disabled by default** to reduce test output noise.
They can be enabled when debugging:

.. code-block:: bash

    SCP_TEST_GUARDS=1 pytest

When enabled, these guards will report any state mutations detected during tests,
helping identify:
- Environment variables added/removed/changed
- Matplotlib rcParams modifications
- Leaked figures
- Preference changes

**Note:** These guards are purely diagnostic - they do NOT enforce test isolation.
Actual isolation is handled by dedicated fixtures like ``isolate_matplotlib_state``
which restores matplotlib state after each test.


Documenting change log
-----------------------

Changes should be reflected in the release notes located in ``whatsnew/changelog.rst``
in the ``docs`` directory of the spectrochempy package.
This file contains an ongoing change log for each release.  Add an entry to this file to
document your fix, enhancement or (unavoidable) breaking change.  Include the
GitHub issue number when adding your entry (using ``(issue #1234)`` where ``1234`` is the
issue/pull request number).

The sections are organised in two groups:

**User-facing sections** (for changes visible to end users):

- ``New Features`` — new public API, functionality or plugins
- ``Bug Fixes`` — corrections to user-visible behaviour
- ``Dependency Updates`` — changes to project dependencies
- ``Breaking Changes`` — API removals or incompatibilities
- ``Deprecations`` — features scheduled for removal

**Developer section** (for maintainers and contributors):

- ``Developer`` — internal changes such as tests, CI, refactoring, tooling,
  documentation infrastructure, and release engineering. Entries should use
  the same project-wide prefix vocabulary as commit messages and pull request
  titles when applicable:

  - ``ENH:`` — developer-facing enhancement or contributor workflow improvement
  - ``FIX:`` — correction of a test, CI or internal bug
  - ``DOC:`` — documentation changes relevant to contributors or maintainers
  - ``TEST:`` — test addition, rework, or regression coverage improvements
  - ``CI:`` — CI/CD workflow changes
  - ``DEV:`` — developer tooling (version bump scripts, local helpers, ...)
  - ``PERF:`` — performance improvements in internal or developer-facing paths
  - ``MAINT:`` — maintenance, refactoring, cleanup
  - ``REL:`` — release-process or release-engineering changes

Private continuous fitting declarations
---------------------------------------

The private ``analysis.curvefitting._continuous_spec`` adapter accepts explicitly
continuous, numerical ``_FitModelSpec`` objects. It lowers them into the existing
Python ``Model``/``Parameters`` graph, including protected computed quantities,
and uses the same ``Optimize`` infrastructure. It never parses script text or
changes the historical ``Optimize._from_model_spec`` route.

The qualified input groups are explicit:

.. list-table:: Private declaration groups
   :header-rows: 1

   * - Component identifier
     - Required local fields
   * - ``gaussianmodel``
     - ``center``, one of ``height``/``area``, one of ``sigma``/``fwhm``
   * - ``lorentzianmodel``
     - ``center``, one of ``height``/``area``, one of ``gamma``/``fwhm``
   * - ``pseudovoigtmodel``
     - ``center``, one of ``height``/``area``, ``fwhm``, ``gaussian_fraction``
   * - ``voigtmodel``
     - ``center``, one of ``height``/``area``, ``sigma``, ``gamma``
   * - ``linearmodel``
     - ``slope``, ``intercept``

Each label becomes a unique ``label_`` prefix. COMMON names remain raw names;
references use full prefixed names or COMMON names. Sharing requires an explicit
relation. Factories enforce the existing Python model domains, bounds, protected
quantities and expression rules. Pseudo-Voigt uses a Gaussian *area* fraction and
an exact common FWHM; Voigt uses convolution widths, including qualified
fixed/linked pure limits, without a total-FWHM parameter. The linear component is
``slope*x + intercept`` on absolute coordinate magnitudes. It is an explicitly
fitted additive component, distinct from the centered historical
``polynomialbaseline`` and automatic ``autobase`` elimination.

``_continuous_definition`` qualifies a detached initial-declaration snapshot:
``_dump_continuous_definition`` writes finite JSON text and
``_load_continuous_definition`` returns a fresh lowered draft plus inert JSON
provenance. Component/parameter order, finite scalar values at float64 precision,
bounds, vary flags and original reference strings survive the round trip.
Computed quantities and private function contexts are rebuilt by the factories,
not serialized as executable definitions. Returned model/parameter/source views
are copied. Loading rejects unknown tags or fields, duplicate names or JSON
fields, incompatible declarations and unsupported metadata instead of silently
discarding them.

The snapshot tag is internal qualification machinery, not a public file-format
or DSL-version decision. Provenance can retain original text and source labels
but does not cause that text to be interpreted. The snapshot contains the initial
configuration, not fitted values, datasets, masks, solver options, a complete
migration dossier or a persistent ``FitResult``. Numerical declarations do not
acquire units, log coordinates or functions from provenance. Public script
syntax, selection and persistence require a separate accepted contract.

The regression bank is in ``test_continuous_spec.py``,
``test_continuous_convolution_spec.py``, ``test_continuous_linear_spec.py`` and
``test_continuous_definition.py`` under ``tests/test_analysis/test_curvefitting``.
It compares direct Python fits on the same grids/masks, parameters, covariance
and named errors, exercises independent copies/refits and invalid declarations,
and checks full-precision snapshot round trips. Historical COMMON remains on its
own compatibility route throughout.
