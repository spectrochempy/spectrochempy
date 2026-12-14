# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Project creation
=======================================

In this example, we create a Project from scratch

"""

# %%

import spectrochempy as scp

# %%
# Create a project with subprojects
# ----------------------------------
proj = scp.Project(
    scp.Project(name="P350", label=r"$\mathrm{M_P}\,(623\,K)$"),
    scp.Project(name="A350", label=r"$\mathrm{M_A}\,(623\,K)$"),
    scp.Project(name="B350", label=r"$\mathrm{M_B}\,(623\,K)$"),
    name="project_1",
    label="main project",
)

proj.projects_names

# %%
# Add datasets to a subproject
# -----------------------------
# Create two datasets:
ir = scp.NDDataset([1.1, 2.2, 3.3], coordset=[[1, 2, 3]])
ir

# %%
tg = scp.NDDataset([1, 3, 4], coordset=[[1, 2, 3]])
tg

# %%
# Add them to the ``A350`` subproject:
proj.A350["IR"] = ir
proj.A350["TG"] = tg

# %%
# Access project members
# -----------------------
proj.A350

# %%
proj

# %%
print(proj.A350.label)

# %%
proj.A350.TG

# %%
# Save and reload
# ----------------
# Use a temporary directory for this example. The file is removed when the
# block ends; choose a permanent directory to keep a saved project.
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    filename = proj.save_as(directory=folder, confirm=False)
    newproj = scp.Project.load(filename)

# %%
newproj

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
