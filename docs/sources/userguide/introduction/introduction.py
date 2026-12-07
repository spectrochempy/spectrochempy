# ---
# jupyter:
#   jupytext:
#     cell_metadata_json: true
#     formats: ipynb,py:percent
#     notebook_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.10.11
#   widgets:
#     application/vnd.jupyter.widget-state+json:
#       state: {}
#       version_major: 2
#       version_minor: 0
# ---

# %% [markdown]
# # Introduction
#
# The **SpectroChemPy** project was developed to provide advanced tools for processing and
# analyzing spectroscopic data, initially for internal purposes within the
# [LCS](https://www.lcs.ensicaen.fr).
#
# The **SpectroChemPy** project is essentially a library written in
# [Python](https://www.python.org) language and provides objects,
# [NDDataset](../../reference/generated/spectrochempy.NDDataset.rst)
# and [Project](../../reference/generated/spectrochempy.Project.rst),
# to hold data, equipped with methods to analyze, transform or display these data in a
# simple way through a python type interface.
#
# The processed data are mainly spectroscopic data from techniques such as IR, Raman or
# NMR, but they are not limited to this type of application, as any type of data can be
# used.

# %% [markdown]
# ## About this user's guide
#
# The guides explain complete workflows and the choices behind them. Start
# with the [quickstart](../../gettingstarted/quickstart.ipynb), then follow the
# first processing workflow below. For short demonstrations, browse the
# [gallery](../../gettingstarted/examples/index.rst). The
# [API reference](../../reference/index.rst) documents signatures and parameters.
#
# ## What to do if questions arise
#
# If, despite this documentation, which we're constantly trying to improve,
# you still have unresolved questions, don't hesitate to post your question on the
# [discussion forum](https://github.com/spectrochempy/spectrochempy/discussions).
# Include the SpectroChemPy version, a small reproducer and the full error
# message when reporting a problem.

# %% [markdown]
# ## How to get started
#
# We assume that the SpectroChemPy package has been correctly
# installed. Otherwise, follow the [SpectroChemPy installation
# procedure](../../gettingstarted/install/index.rst).

# %% [markdown]
# ### Writing and executing SpectroChemPy scripts
#
# If you are already an experienced `python` user, you can certainly use your favorite
# IDE to run your scripts, debug them and display the results. But if you want an easier
# way, especially if you are a beginner, we recommend you to use `Jupyter Lab` to do it.
# To get started, you can follow this link : [Jupyter Lab interface](interface.rst).

# %% [markdown]
# ### Loading the API
#
# Before using SpectroChemPy, we need to load the **API
# (Application Programming Interface)**: it exposes many
# objects and functions.
#
# The recommended import keeps SpectroChemPy objects and methods together
# in the `scp` namespace:
#
# In the first syntax we load the library into a namespace called `scp`
# (we recommend this name, but you can choose whatever
# you want - except something already in use):

# %%
import spectrochempy as scp

nd = scp.NDDataset()


# %% [markdown]
# Alternatively, you can also load only the objects and function required by your
# application:

# %%
from spectrochempy import NDDataset

nd = NDDataset()


# %%
nd

# %% [markdown]
# ## Where to go next?

# %% [markdown]
# The ``User's guide & tutorial`` section is divided into several sections describing the main features of spectrochempy.
#
# * [Core objects](../objects/index.rst) : This is really the starting point for understanding how SpectroChemPy works. In fact, virtually all the functions offered by the API use one of these objects: `NDDataset` (the most important!) or `Project`.
#
# * [Import & export](../importexport/index.rst) : This part shows how to import spectroscopic data and transform it into an NDDataset, the object on which processing and analysis procedures will then be applied.
#
# * [Processing](../processing/index.rst) : This section explains how to prepare datasets for future analysis. By processing, we mean methods which generally return the same dataset transformed by mathematical operations (for example, this may be a `sqrt` or `log` operation, or a `fft` operation or many others), or part of a dataset transformed by a slicing or concatenation operation.
#
# * [Analysis](../analysis/index.rst) : This section presents the analysis methods implemented in SpectroChemPy. Generally speaking, analysis methods are any methods used to extract properties or characteristics from one or more NDDatasets. Analysis methods include statistical methods (mean, standard deviation, etc.), peaks, integration, etc.
# But perhaps the most important is the implementation of various chemometrics methods (PCA, PLS-R, EFA, MCR-ALS, ...), data fit methods, and baseline extraction.
#
# * [Plotting](../plotting/index.rst) : Finally, this section attempts to give the basics for using the plot methods included in SpectroChemPy.  These methods do not claim to cover all needs, and so it may be worthwhile for the user to learn how to use packages such as matplotlib, on which the methods described in this section are based.

# %% [markdown]
# ## Introductory walkthroughs
#
# %% [raw] raw_mimetype="text/restructuredtext"
# .. toctree::
#    :maxdepth: 1
#
#    First spectral processing workflow <first_workflow>
#    Jupyter interface <interface>
#    Markdown in notebooks <mdcheatsheet>
