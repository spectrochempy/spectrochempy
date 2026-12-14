# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Reading datasets
================

In this example, we show the use of the generic ``read`` method to create datasets
from local or remote files.
"""

# %%
# First we need to import the spectrochempy API package
import spectrochempy as scp

# %%
# Import dataset from local files
# -------------------------------
# Read an IR dataset recorded in Omnic format (``.spg`` extension).
# We just pass the file name as parameter.
dataset = scp.read("irdata/nh4y-activation.spg")
dataset

# %%
_ = dataset.plot(style="paper")

# %%
# ``read`` accepts strings and ``Path`` objects, created here with ``scp.pathclean``.
filename = scp.pathclean("irdata/nh4y-activation.spg")
dataset = scp.read(filename)

# %%
# If the supplied argument is a directory, then the whole directory is read at once.
# By default, the different files will be merged along the first dimension (y).
# However, for this to work, the second dimension (x) must be compatible (same size)
# or else a WARNING appears. To avoid the warning and get individual spectra, you can
# set ``merge`` to ``False`` . This test-data directory may also contain historical
# trusted native ``.scp`` archives, which require explicit legacy opt-in.
dataset_list = scp.read("irdata", merge=False, allow_unsafe_legacy=True)
dataset_list

# %%
# to get full details on the parameters that can be used, look at the API documentation:
# ``spectrochempy.read`` .

# %%
# Import dataset from remote files
# --------------------------------
# To download and read file from remote server you can use urls.
dataset_list = scp.read("https://www.eigenvector.com/data/Corn/corn.mat")

# %%
# The MATLAB file contains seven arrays. With the default merge setting,
# compatible arrays are combined into fewer datasets. The native view shows
# their names and shapes; ``dataset_list.names`` retrieves the names in Python.
dataset_list

# %%
# Select a dataset by name
# ------------------------
# ``select_by_name`` returns the first name containing the supplied text,
# ignoring case. Here the property values retain their original file name.
properties = dataset_list.select_by_name("propvals")
properties

# %%
# A merged dataset can have an automatically generated name. Select the
# largest two-dimensional dataset without relying on its position in the list.
spectra = dataset_list.select_largest(ndim=2)
spectra

# %%
# The `eigenvector.com <https://eigenvector.com>`__ website contains the same data in a
# compressed (zipped) format:
# `corn.mat_.zip <https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip>`__ .
# This can also be used by the ``read`` method.
dataset_list = scp.read(
    "https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip"
)
dataset_list

# %%
# Plot each of the datasets
for imported_dataset in dataset_list:
    _ = imported_dataset.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
