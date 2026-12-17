"""Static interface for ``spectrochempy.iris``."""

from . import IrisPlugin as IrisPlugin
from . import batch_iris as batch_iris
from . import batch_iris_analysis as batch_iris_analysis
from . import compare_kernel_models as compare_kernel_models
from . import compare_kernels as compare_kernels
from . import iris_analysis_report as iris_analysis_report
from . import iris_report as iris_report
from . import plot_distribution_grid as plot_distribution_grid
from . import plot_kernel_comparison as plot_kernel_comparison
from ._core import IRIS as IRIS
from ._core import IrisKernel as IrisKernel
from ._plotting import plot_iris_distribution as plot_iris_distribution
from ._plotting import plot_iris_lcurve as plot_iris_lcurve
from ._plotting import plot_iris_merit as plot_iris_merit
