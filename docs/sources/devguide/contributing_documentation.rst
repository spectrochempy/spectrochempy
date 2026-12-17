.. _contributing_documentation:

Contributing to Documentation
=============================

Documentation is crucial for SpectroChemPy. You don't need to be an expert to help - if something isn't clear, improving it helps everyone!

.. contents:: Contents
   :local:
   :depth: 2

Documentation Structure
-----------------------

SpectroChemPy documentation consists of:

1. **Docstrings** in the code (API reference)
2. **Guides and tutorials** in the ``docs/`` folder
3. **Examples** in Jupyter notebooks

We use:

- **reStructuredText** (reST) markup
- **Sphinx** documentation builder
- **NumPy docstring standard**
- **Jupyter notebooks** for tutorials

Documentation Sources
---------------------

API Documentation
~~~~~~~~~~~~~~~~~

- Lives in docstrings within Python code
- Follows :ref:`NumPy docstring standard <docstring>`
- Examples are tested during builds
- Located in ``docs/reference``

Guides & Tutorials
~~~~~~~~~~~~~~~~~~
- Written in reST or Jupytext Python files with ``# %%`` cells
- Located in ``docs/sources/userguide/``
- Edit the Jupytext ``.py`` source; the build generates and executes its
  paired ``.ipynb`` file. Do not commit generated notebooks.
- Provide high-level overviews and examples
- All code examples are tested

Store scientific references in ``docs/sources/reference/bibliography.bib``
and use Sphinx citation roles in guides, gallery prose and API docstrings.
Reuse existing entries instead of writing author, journal and DOI lists by
hand. Keep direct links needed to access datasets, software and licenses.

In Jupytext Markdown cells, use the interpreted-text form so Pandoc passes
the citation role to Sphinx::

   `eilers:2003`{.interpreted-text role="cite:p"}

Use reST citation roles directly in reST documents and raw reST cells.

Prefer an object's existing rich representation when it helps the reader:
leave the object as the last expression of its cell or example block. Use
``_ = operation(...)`` for an unused return value, such as a plot's axes or
an exported file path. Keep outputs that explain the result. If an object has
no useful rich representation, record that presentation gap for a separate
change rather than adding formatting machinery to the example.

Construct paths with ``scp.pathclean(...)`` when it provides the required
operation, rather than importing ``Path`` just to construct a filename. It
returns a standard path object, so path methods remain available. Keep direct
``pathlib`` use when that API is itself the subject of the explanation.

Place imports of demonstration helpers, such as ``TemporaryDirectory``, near
their first use. Explain that temporary output is removed at the end of the
``with`` block and show how to choose a permanent path for files to keep.

Gallery Examples
~~~~~~~~~~~~~~~~

Add gallery scripts under ``src/spectrochempy/examples/<category>/`` and
use the ``plot_<topic>.py`` naming convention. Keep their input datasets
in ``docs/data/``, alongside the data used by tutorial notebooks, rather
than beside the scripts. Plugin examples stay in their plugin's examples
directory. Use the preview commands below to execute either kind of page.

Keep each gallery example focused on one task and its useful result. Put
method explanations, parameter comparisons, scientific qualifications and
extended workflows in the user guide, and link to that guide from the example.
Keep the input preparation needed to run the example reproducibly, as well
as the essential assumptions and limits of the demonstrated operation.

Use a short introduction followed by named steps, separated with ``# %%``
and reST comment headings. Sphinx-Gallery renders these as **code followed by
its output**. A script containing only a docstring and one code block instead
uses Sphinx-Gallery's output-first layout; avoid that structure. Show the code
that produces a figure before the figure, and keep diagnostic output concise.

End Core gallery scripts with the display block below. The separate ``# %%``
keeps the previous block's useful rich output. Sphinx-Gallery hides the final
block from the page and notebook while preserving it in the downloaded Python
source. The guard avoids opening figure windows when importing the script::

   # %%

   # sphinx_gallery_start_ignore
   if __name__ == "__main__":
       scp.show()
   # sphinx_gallery_end_ignore

Explain script execution once in the gallery introduction instead of repeating
an instruction to uncomment ``scp.show()`` in every example.

Select a representative result with ``sphinx_gallery_thumbnail_number`` when
an example produces several figures. Check that the selected image remains
readable at thumbnail size. Within a scientific section, introductory examples
should precede variants and advanced cases; the explicit reading orders live
in ``docs/gallery_style.py``, with remaining examples sorted by filename.

Building Documentation
----------------------

Quick Start
~~~~~~~~~~~
1. Set up development environment (:ref:`guide <contributing.environment>`)
2. From the repository root, build HTML::

    python docs/make.py html

3. View at ``build/html/index.html``

For documentation-only edits where executing examples is not needed, use::

    python docs/make.py --no-exec html

On the published site, the root contains the latest stable documentation.
Unreleased documentation from ``master`` is published under ``latest/``.
Stable releases also remain available under version directories such as
``VERSION/``. The stable snapshot is built from its published Git tag and is
never replaced with documentation built from ``master``. Documentation-focused
branches publish identifiable previews under their sanitized branch name and do
not redirect to stable documentation.

Build Options
~~~~~~~~~~~~~

- Full rebuild::

    python docs/make.py clean
    python docs/make.py html

- Build a single file::

    python docs/make.py --single-doc <path-to-file-relative-to-docs>.rst
    python docs/make.py --single-doc <path-to-file-relative-to-docs>.ipynb

- Build a single directory::

    python docs/make.py --directory <path-to-directory-relative-to-docs>

- Build a single API entry::

    python docs/make.py --single-doc spectrochempy.<class-or-method-name>
    # where ``<class-or-method-name>`` is the name of an importable method in the API.

Preview a Gallery Example or Tutorial
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the repository root, use the documentation environment to render the
page you are editing. For a gallery example, pass the script path relative to
the repository root. This also works with scripts under a plugin's
``examples/`` directory.

.. code-block:: bash

    python -m docs.make html --gallery-example src/spectrochempy/examples/core/a_nddataset/plot_a_create_dataset.py

For a tutorial, pass its Jupytext source path relative to ``docs/sources/``.
The preview reads the Python file directly.

.. code-block:: bash

    python -m docs.make html --single-doc userguide/plotting/plot_types.py

Each command prints the absolute path to the generated HTML page under
``build/preview/``. Open that page in a browser and keep the surrounding
files so its styles and figures load. The preview uses the data and plugins
available in the local documentation environment. Tutorials also need a
working Jupyter ``python3`` kernel. For prose or layout edits, add
``--no-exec`` to render the page without running its code or regenerating its
figures.

If your browser or editor preview needs an HTTP URL, reuse a local server
already serving this worktree's ``build/preview/`` directory. To start one,
run this command from the repository root.

.. code-block:: bash

    python -m http.server 8765 --bind 127.0.0.1 --directory build/preview

If port 8765 is busy, choose a free port and use it in the preview URL.
Append the printed HTML path relative to ``build/preview/`` to
``http://127.0.0.1:8765/``. After editing, rerun the preview command and
refresh the page in your browser. The URL works while the server is running.

Documentation Data
~~~~~~~~~~~~~~~~~~

Public input data for the tutorials and galleries is versioned in
``docs/data/``. The normal build verifies its size and SHA-256 manifest,
then selects this directory for Sphinx examples and notebook kernels.
It does not download or extract the full ``spectrochempy_data`` repository.
These files are excluded from wheel and source distributions. Corn remains
separate, as described below.

Put reusable external datasets in ``spectrochempy_data`` with their source,
attribution and redistribution licence, and mirror only the required inputs
in ``docs/data/``. Prefer public SCP readers and data downloading over extra
imports in user-facing examples. When SCP can supply the input, keep direct
HTTP requests and archive extraction out of the example. Publish shared data
before publishing an example that relies on downloading it.

Adding or Updating Input Files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Put only the files needed by the example or notebook in
   ``docs/data/<data-family>/<dataset>/``. When copying an existing fixture,
   retain its path relative to the original ``testdata/`` directory.
2. Preserve the original file bytes and attribution notices. For a new
   dataset, add a README recording the source URL or DOI, version, authors
   and license. Keep private data such as Corn outside this directory.
3. Update ``docs/data/manifest.json`` with the relative path, byte count
   and SHA-256 for each added or changed file, including dataset notices.
   Keep its source revision accurate; document additions from other sources
   in their dataset README. Do not include generated plots or exported data.
4. Run the affected gallery or tutorial preview, then the full documentation
   build to check that the selection is sufficient. A missing or changed
   input fails verification instead of triggering a full-corpus download.

For example, inspect a fixture's manifest values from the repository root:

.. code-block:: python

    import hashlib
    import spectrochempy as scp

    data = scp.pathclean("docs/data")
    path = data / "irdata/nh4y-activation.spg"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(path.relative_to(data).as_posix(), path.stat().st_size, digest)

See ``docs/data/README.md`` for the current selection's provenance.

Reading Data in Examples and Notebooks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use paths relative to ``scp.preferences.datadir`` in both gallery scripts
and Jupytext notebooks. The documentation builder sets this preference to
the checkout's ``docs/data/`` before executing each page. The reader resolves
its relative input there; it does not depend on the script or notebook's
working directory.

.. code-block:: python

    import spectrochempy as scp

    dataset = scp.read("irdata/nh4y-activation.spg", local_only=True)

For a format-specific reader, use the same path and option, for example
``scp.read_omnic("irdata/nh4y-activation.spg", local_only=True)``. For NumPy
or ordinary file I/O, obtain the full path from the preference:

.. code-block:: python

    filename = scp.preferences.datadir / "ramandata/hoyer_hess_2024/Fig_2-a-c_raw-data.txt"
    with filename.open("rb") as stream:
        first_line = stream.readline()

Do not hardcode ``docs/data/``, a home directory or ``../`` paths in the
example itself. Use ``local_only=True`` for local-only reads and examples
of missing files, so the reader cannot try a remote fallback. Keep data
retrieval out of the executed documentation path.

Outside a documentation build, the preference points to the user's usual
data directory; installing SpectroChemPy does not install ``docs/data/``.
State how a standalone reader can obtain any new dataset. The Raman examples
use the local fixture when present and request the missing file through
``scp.read(relative_path, download_only=True)`` from ``spectrochempy_data``.
Corn uses the separate environment variables below.
For a one-off run from a checkout, prefer the gallery or tutorial preview
command: it selects the bundled data and isolates saved preferences. Setting
``scp.preferences.datadir`` manually persists in the user's configuration.

Documentation CI Artifacts
~~~~~~~~~~~~~~~~~~~~~~~~~~

Trusted upstream master/tag builds use a private copy of the Eigenvector
Corn dataset. Its source, size and SHA-256 are pinned in
``.github/data/corn.json``. The read-only deploy key
``SCPY_CORN_DATA_SSH_KEY`` grants access only to the private
``spectrochempy/spectrochempy-ci-data`` repository; the repository variable
``SCPY_CORN_DATA_REVISION`` pins its full commit SHA. Updating that revision
or the checksum is an explicit maintainer operation.

The staging action verifies the file before placing the raw MAT file and a
ZIP containing it in the runner's temporary directory. It exports
``SCPY_CORN_DATA`` and ``SCPY_CORN_ZIP`` for the examples, then removes the
private checkout. The working copies are removed after execution and are
outside the public test-data cache and documentation artifact inputs.
Do not add these files to public caches, artifacts or data repositories.

Pull request jobs in ``test_package.yml`` generate a deterministic synthetic
fixture instead of downloading Corn. It preserves the seven MATLAB DSO datasets,
their dimensions, names, ordering and property labels. Spectra and properties
share seeded latent variables, so PLS and cross-validation smoke tests exercise
learnable relationships. These data are not experimental Corn, a scientific
benchmark, or evidence that preprocessing improves prediction.

The generator is versioned source, not a binary fixture or a new dependency.
To run the same checks locally (Bash)::

    scratch=$(mktemp -d)
    python .github/workflows/scripts/prepare_synthetic_corn.py \
        --directory "$scratch/data" --env-file "$scratch/env"
    while IFS= read -r entry; do export "$entry"; done < "$scratch/env"
    python -m pytest tests/test_core/test_readers/test_read.py -k eigenvector_corn
    python -m pytest tests/test_docs/test_py_in_docs.py \
        -k 'plot_cross_validation or test_nbsphinx_script_[import]'
    unset SCPY_CORN_DATA SCPY_CORN_ZIP SCPY_CORN_SYNTHETIC
    rm -r "$scratch"

Set ``TMPDIR`` to a suitable scratch location if the default temporary filesystem
is small. The raw MAT and ZIP carry an explicit synthetic marker, also exported
as ``SCPY_CORN_SYNTHETIC=1``. Documentation builds reject these inputs, even if
the marker environment variable is removed. Do not publish their plots or scores
as real-Corn results. No generated fixture is uploaded or cached by CI.

Trusted master/tag tests and documentation builds retain verified real Corn.
The docs-artifact workflow and external Read the Docs previews keep their current
real-data download/omission policy; they never generate synthetic Corn. Local
users may point ``SCPY_CORN_DATA`` and ``SCPY_CORN_ZIP`` to their real Corn files.
Readers, executable examples and tutorials use the same processing paths with
either input; real-Corn checksums and scientific reference results are unchanged.

Pull requests validate the Sphinx site and API reference without running the
tutorial notebooks or gallery scripts. Changes to executable documentation
trigger the complete validation on GitHub Actions. Add the ``docs-full`` label
to request the complete validation on any pull request. Use it when a Core or
plugin change can affect examples or tutorials whose sources are unchanged.
Check the gallery, tutorial and integrated Sphinx jobs, and record the result
in the PR checklist. The label also applies to subsequent commits until removed.
Read the Docs pull request previews render without execution.

The Documentation artifact prototype workflow executes the tutorials and
gallery nightly on the default branch and on manual dispatch. Read the Docs
can publish these results for the matching master commit. The release
documentation channels continue to execute notebooks and examples on RTD.
The tutorial job saves executed notebooks. The gallery job saves generated
reStructuredText, figures, thumbnails, downloads, and API backreferences.
The final job checks the commit and file hashes of both artifacts before
rendering one Sphinx site with the usual configuration and document paths.
Download the HTML artifact from the workflow run to inspect the result.

Use the pinned Sphinx-Gallery version from the documentation dependencies.
Version 0.22.1 includes portable backreference filenames: local Python classes
may have ``<locals>`` in their qualified names, but ``<`` and ``>`` are rejected
by GitHub's artifact uploader. The qualified names remain available in the
backreference JSON, including the API mini-galleries. The source artifact
format and its commit, package-version and file-hash checks are unchanged.

Before enabling artifact mode in production, validate it on a separate Read
the Docs test project with the same build time limit. Configure
``SCPY_RTD_DOCS_ARTIFACTS=1`` and set ``SCPY_RTD_GITHUB_TOKEN`` as a private
environment variable with read access to Actions in the SpectroChemPy
repository. Verify that the hosted build uses artifacts from its exact
checkout SHA and installed SpectroChemPy version, keeps the expected URLs and navigation, and completes within
the time limit, including dependency installation, the CI wait, and rendering.
If the concurrent workflow and RTD build exceed that limit, arrange for CI to
finish before triggering RTD. External pull request previews execute their
sources inside RTD.

RTD waits up to 15 minutes for a successful workflow with both artifacts for
its checkout. If artifacts expire, start a new workflow run with
``workflow_dispatch`` in the upstream SpectroChemPy repository. Verify that
the run uses the exact checkout SHA and retry RTD once CI succeeds. If the
ref has moved and you need the old SHA, dispatch CI on a temporary branch at that SHA and build
the corresponding RTD version of the temporary branch. To retry the original
RTD version instead, generate artifacts for its current SHA. To restore
execution inside RTD, unset ``SCPY_RTD_DOCS_ARTIFACTS``.

An immutable release checkout keeps its own dependency pins. Re-running the
artifact workflow for an older release does not apply a dependency fix from
``master``. In particular, the 1.4.0 checkout pins Sphinx-Gallery 0.19.0 and
must keep native RTD execution while no compatible artifact pair exists for
its exact commit and package version. Do not move its Git tag or substitute
artifacts from a newer commit. Keep the project-wide artifact flag unset
until every affected RTD version has a qualified artifact path; use a separate
test project to qualify the corrected checkout first.

If all artifact-production runs for the checkout have completed and the
most recent run failed, RTD stops with a link to that run rather than
waiting for the full timeout. An active retry can still complete, and an
existing usable pair from a successful run for the same SHA is preferred.

The documentation commands emit ``[docs-build]`` start/end markers and
elapsed times for dependency imports, gallery execution, artifact lookup,
download/extraction, manifest verification and HTML rendering. Exceptions
are also written to the original standard-error stream so gallery output
capture does not hide their traceback. During command execution, Python
thread stacks are dumped every two minutes until the command finishes.
Use the last phase marker and stacks to distinguish a slow or blocked
operation from a missing artifact. These diagnostics do not establish the
cause of a timeout on their own.

Writing Tips
------------

1. Use active voice
2. Be concise
3. Include practical examples
4. Test all code examples
5. Link related sections
6. Follow :ref:`docstring guide <docstring>`

See the `Sphinx reStructuredText primer <https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`_
for detailed syntax guide.

Optional Corn input in documentation previews
---------------------------------------------

Corn remains separate from ``docs/data``. Documentation preparation uses the
verified local Corn input when available. If its public download is unavailable
for a preview, Corn gallery examples are shown as source without executing them;
the generated pages and build summary say which results were omitted.

For a notebook section that depends on Corn, mark every dependent code cell
with ``# %% tags=["requires-corn"]`` in its Jupytext Python source. Keep
independent cells untagged, including cells after the Corn section. The build
skips only the tagged cells when Corn is unavailable, adds an explanatory note,
and keeps the code runnable in the downloaded notebook. When Corn is available,
all cells execute normally. A broken configured local fixture or a failed
checksum remains an error. Trusted ``latest`` builds require the private input
and retain complete executed results.

Search across external plugin documentation
-------------------------------------------

The header Search button uses the Read the Docs search modal. Its default
scope combines Core with the external RTD projects registered in
``docs/documentation-search.json``. Project checkboxes narrow that scope;
leaving all unchecked searches all registered projects for the current version.
The keyboard shortcut uses the same modal.

Each registry entry declares a display ``label``, an RTD ``project`` slug and
explicit ``versions`` mappings from Core RTD version slugs to plugin RTD version
slugs. Add each externally hosted plugin here once its documentation is indexed
by RTD. Plugins documented inside Core are already included in the Core index.
Other documentation hosts require a search adapter before they can participate.

Keep the version mappings explicit: an unmapped archived Core version retains
its native search rather than silently using the newest plugin documentation.
The integration uses the RTD component's ``loadConfig`` method; if that method
is unavailable, native RTD search remains available. Builds without RTD retain
the theme's local Sphinx search.

.. _gallery-catalog:

Versioned gallery catalog
-------------------------

Each version of the HTML documentation ships ``gallery.json`` beside
``index.html``. For example, the candidate channel uses
``https://www.spectrochempy.fr/prerelease/gallery.json``. Substitute the
desired version or channel for ``prerelease``. Resolve both links in an entry
against the catalog URL, including its version prefix. Read the resulting
notebook as nbformat JSON. A selection of fields from the IR PCA example is:

.. code-block:: json

   {
     "id": "analysis/a_decomposition/plot_pca_spec",
     "title": "Explore an IR series with PCA",
     "methods": ["PCA"],
     "datasets": ["irdata/nh4y-activation.spg"],
     "html": "gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_pca_spec.html",
     "notebook": "_downloads/29fb9560e98c6ec1d3dd9099f1de32f4/plot_pca_spec.ipynb"
   }

Schema version 1 has four root fields: integer ``schema_version``,
SpectroChemPy release string ``version``, Git commit ``source_revision``
(or ``null``), and ``examples``, sorted by ID. The ID is the extensionless
path under the gallery source root and survives title and channel changes.
Download paths are build outputs and should always be read from the catalog.

Each entry has a ``title``, introductory ``summary`` (nullable), gallery
``section``, list of ``sections`` (headings), and relative ``html`` and
``notebook`` URLs. A missing download is explicitly ``null``. The
``origin`` is ``core`` or ``plugin``; ``plugin`` is the distribution name
or ``null``. The catalog covers the examples built in this site, including
plugin contributions. Cards linking to separately hosted galleries belong to
their respective sites. A partial build can have a smaller or empty list.

``requires`` lists known additional prerequisites. ``methods`` and
``datasets`` are searchable strings inferred from recognizable SpectroChemPy
calls under ``scp`` and literal reader paths. Annotate techniques used via
instance methods, such as ``region.snv()``, when the receiver type is known
to the author. These lists accept new names. A ``null``
list means unknown and an explicit empty list means none declared. To supply
scientific metadata in a core or plugin example, add a reST meta directive
to its opening docstring, after the introductory paragraph::

   .. meta::
      :gallery-methods: PCA, variance threshold
      :gallery-datasets: irdata/nh4y-activation.spg

Use comma-separated values. Use ``gallery-requires`` for extra prerequisites.
Plugin authors can also supply metadata in their gallery manifest.
