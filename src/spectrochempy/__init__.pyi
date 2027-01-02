# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

# ruff: noqa

__all__ = [
    "analysis",
    "api",
    "application",
    "carroucell",
    "constraints",
    "core",
    "extern",
    "ipython",
    "iris",
    "nmr",
    "perkinelmer",
    "plotting",
    "plugins",
    "processing",
    "reporting",
    "tensor",
    "testing",
    "utils",
]

from . import analysis
from . import api
from . import application
from . import constraints
from . import core
from . import extern
from . import ipython
from . import plotting
from . import plugins
from . import processing
from . import reporting
from . import testing
from . import utils

from .analysis.correlation_spectroscopy import (
    Correlation2DResult as Correlation2DResult,
)
from .analysis.correlation_spectroscopy import (
    correlation_spectroscopy as correlation_spectroscopy,
)
from .analysis.cross_validation import CrossValidationResult as CrossValidationResult
from .analysis.cross_validation import cross_validate as cross_validate
from .analysis.crossdecomposition.pls import PLSRegression as PLSRegression
from .analysis.curvefitting._models import asymmetricvoigt as asymmetricvoigt
from .analysis.curvefitting._models import asymmetricvoigtmodel as asymmetricvoigtmodel
from .analysis.curvefitting._models import complex_gaussian as complex_gaussian
from .analysis.curvefitting._models import complex_lorentzian as complex_lorentzian
from .analysis.curvefitting._models import complex_pseudovoigt as complex_pseudovoigt
from .analysis.curvefitting._models import complex_voigt as complex_voigt
from .analysis.curvefitting._models import gaussian as gaussian
from .analysis.curvefitting._models import gaussianmodel as gaussianmodel
from .analysis.curvefitting._models import lorentzian as lorentzian
from .analysis.curvefitting._models import lorentzianmodel as lorentzianmodel
from .analysis.curvefitting._models import polynomial as polynomial
from .analysis.curvefitting._models import polynomialbaseline as polynomialbaseline
from .analysis.curvefitting._models import pseudovoigt as pseudovoigt
from .analysis.curvefitting._models import pseudovoigtmodel as pseudovoigtmodel
from .analysis.curvefitting._models import sigmoid as sigmoid
from .analysis.curvefitting._models import sigmoidmodel as sigmoidmodel
from .analysis.curvefitting._models import voigt as voigt
from .analysis.curvefitting._models import voigtmodel as voigtmodel
from .analysis.curvefitting.elementary_models import ConstantModel as ConstantModel
from .analysis.curvefitting.elementary_models import PolynomialModel as PolynomialModel
from .analysis.curvefitting.elementary_models import SigmoidModel as SigmoidModel
from .analysis.curvefitting.linearregression import LSTSQ as LSTSQ
from .analysis.curvefitting.linearregression import NNLS as NNLS
from .analysis.curvefitting.model import LinearModel as LinearModel
from .analysis.curvefitting.model import Model as Model
from .analysis.curvefitting.model import Parameter as Parameter
from .analysis.curvefitting.model import Parameters as Parameters
from .analysis.curvefitting.optimize import Optimize as Optimize
from .analysis.curvefitting.peak_models import GaussianModel as GaussianModel
from .analysis.curvefitting.peak_models import LorentzianModel as LorentzianModel
from .analysis.curvefitting.peak_models import PseudoVoigtModel as PseudoVoigtModel
from .analysis.curvefitting.peak_models import VoigtModel as VoigtModel
from .analysis.curvefitting.simulation import simulate_peaks as simulate_peaks
from .analysis.decomposition.efa import EFA as EFA
from .analysis.decomposition.fast_ica import FastICA as FastICA
from .analysis.decomposition.mcrals import MCRALS as MCRALS
from .analysis.decomposition.nmf import NMF as NMF
from .analysis.decomposition.pca import PCA as PCA
from .analysis.decomposition.simplisma import SIMPLISMA as SIMPLISMA
from .analysis.decomposition.svd import SVD as SVD
from .analysis.decomposition.varpro import VarPro as VarPro
from .analysis.evaluation import (
    RegressionEvaluationResult as RegressionEvaluationResult,
)
from .analysis.integration.exact import IntegrationResult as IntegrationResult
from .analysis.integration.exact import integrate as integrate
from .analysis.integration.integrate import simpson as simpson
from .analysis.integration.integrate import trapezoid as trapezoid
from .analysis.integration.region import (
    RegionIntegrationResult as RegionIntegrationResult,
)
from .analysis.integration.region import integrate_region as integrate_region
from .analysis.integration.regions import (
    RegionIntegrationResults as RegionIntegrationResults,
)
from .analysis.integration.regions import integrate_regions as integrate_regions
from .analysis.kinetic.kineticutilities import ActionMassKinetics as ActionMassKinetics
from .analysis.kinetic.kineticutilities import PFR as PFR
from .analysis.model_selection import GroupKFold as GroupKFold
from .analysis.model_selection import KFold as KFold
from .analysis.model_selection import LeaveOneOut as LeaveOneOut
from .analysis.peakfinding.characterization import (
    PeakCharacterizationResult as PeakCharacterizationResult,
)
from .analysis.peakfinding.characterization import (
    characterize_peaks_1d as characterize_peaks_1d,
)
from .analysis.peakfinding.characterization import (
    characterize_peaks_2d as characterize_peaks_2d,
)
from .analysis.peakfinding.peakfinding import PeakFindingResult as PeakFindingResult
from .analysis.peakfinding.peakfinding import PeakTable as PeakTable
from .analysis.peakfinding.peakfinding import find_peaks as find_peaks
from .analysis.pipeline import Pipeline as Pipeline
from .analysis.segmentation import segment_regions as segment_regions
from .analysis.similarity import cosine_similarity as cosine_similarity
from .analysis.similarity import vector_angle as vector_angle
from .application.application import CRITICAL as CRITICAL
from .application.application import DEBUG as DEBUG
from .application.application import ERROR as ERROR
from .application.application import INFO as INFO
from .application.application import NO_DISPLAY as NO_DISPLAY
from .application.application import WARNING as WARNING
from .application.application import debug_ as debug_
from .application.application import error_ as error_
from .application.application import get_config_dir as get_config_dir
from .application.application import get_loglevel as get_loglevel
from .application.application import info_ as info_
from .application.application import set_loglevel as set_loglevel
from .application.application import warning_ as warning_
from .application.check_update import check_update as check_update
from .application.info import __citation__ as __citation__
from .application.info import __version__ as __version__
from .application.info import authors as authors
from .application.info import cite as cite
from .application.info import contributors as contributors
from .application.info import copyright as copyright
from .application.info import description as description
from .application.info import icon as icon
from .application.info import license as license
from .application.info import long_description as long_description
from .application.info import name as name
from .application.info import release as release
from .application.info import release_date as release_date
from .application.info import url as url
from .application.info import version as version
from .application.preferences import preferences as preferences
from .core.dataset.arraymixins.ndio import load as load
from .core.dataset.arraymixins.ndmath import abs as abs
from .core.dataset.arraymixins.ndmath import absolute as absolute
from .core.dataset.arraymixins.ndmath import all as all
from .core.dataset.arraymixins.ndmath import amax as amax
from .core.dataset.arraymixins.ndmath import amin as amin
from .core.dataset.arraymixins.ndmath import any as any
from .core.dataset.arraymixins.ndmath import arange as arange
from .core.dataset.arraymixins.ndmath import argmax as argmax
from .core.dataset.arraymixins.ndmath import argmin as argmin
from .core.dataset.arraymixins.ndmath import around as around
from .core.dataset.arraymixins.ndmath import average as average
from .core.dataset.arraymixins.ndmath import clip as clip
from .core.dataset.arraymixins.ndmath import conj as conj
from .core.dataset.arraymixins.ndmath import conjugate as conjugate
from .core.dataset.arraymixins.ndmath import coordmax as coordmax
from .core.dataset.arraymixins.ndmath import coordmin as coordmin
from .core.dataset.arraymixins.ndmath import cos as cos
from .core.dataset.arraymixins.ndmath import cumsum as cumsum
from .core.dataset.arraymixins.ndmath import diag as diag
from .core.dataset.arraymixins.ndmath import diagonal as diagonal
from .core.dataset.arraymixins.ndmath import empty as empty
from .core.dataset.arraymixins.ndmath import empty_like as empty_like
from .core.dataset.arraymixins.ndmath import exp as exp
from .core.dataset.arraymixins.ndmath import eye as eye
from .core.dataset.arraymixins.ndmath import fromfunction as fromfunction
from .core.dataset.arraymixins.ndmath import fromiter as fromiter
from .core.dataset.arraymixins.ndmath import full as full
from .core.dataset.arraymixins.ndmath import full_like as full_like
from .core.dataset.arraymixins.ndmath import geomspace as geomspace
from .core.dataset.arraymixins.ndmath import identity as identity
from .core.dataset.arraymixins.ndmath import linspace as linspace
from .core.dataset.arraymixins.ndmath import log as log
from .core.dataset.arraymixins.ndmath import log10 as log10
from .core.dataset.arraymixins.ndmath import logspace as logspace
from .core.dataset.arraymixins.ndmath import max as max
from .core.dataset.arraymixins.ndmath import mean as mean
from .core.dataset.arraymixins.ndmath import min as min
from .core.dataset.arraymixins.ndmath import normal as normal
from .core.dataset.arraymixins.ndmath import ones as ones
from .core.dataset.arraymixins.ndmath import ones_like as ones_like
from .core.dataset.arraymixins.ndmath import pipe as pipe
from .core.dataset.arraymixins.ndmath import ptp as ptp
from .core.dataset.arraymixins.ndmath import random as random
from .core.dataset.arraymixins.ndmath import rms as rms
from .core.dataset.arraymixins.ndmath import round as round
from .core.dataset.arraymixins.ndmath import round_ as round_
from .core.dataset.arraymixins.ndmath import sin as sin
from .core.dataset.arraymixins.ndmath import std as std
from .core.dataset.arraymixins.ndmath import sum as sum
from .core.dataset.arraymixins.ndmath import var as var
from .core.dataset.arraymixins.ndmath import zeros as zeros
from .core.dataset.arraymixins.ndmath import zeros_like as zeros_like
from .core.dataset.coord import Coord as Coord
from .core.dataset.coordset import CoordSet as CoordSet
from .core.dataset.nddataset import NDDataset as NDDataset
from .core.project.project import Project as Project
from .core.readers.download import download_nist_ir as download_nist_ir
from .core.readers.download import load_iris as load_iris
from .core.readers.importer import read as read
from .core.readers.importer import read_dir as read_dir
from .core.readers.read_csv import read_csv as read_csv
from .core.readers.read_jcamp import read_jcamp as read_jcamp
from .core.readers.read_labspec import read_labspec as read_labspec
from .core.readers.read_matlab import read_mat as read_mat
from .core.readers.read_matlab import read_matlab as read_matlab
from .core.readers.read_omnic import read_omnic as read_omnic
from .core.readers.read_omnic import read_spa as read_spa
from .core.readers.read_omnic import read_spg as read_spg
from .core.readers.read_omnic import read_srs as read_srs
from .core.readers.read_opus import read_opus as read_opus
from .core.readers.read_quadera import read_quadera as read_quadera
from .core.readers.read_soc import read_ddr as read_ddr
from .core.readers.read_soc import read_hdr as read_hdr
from .core.readers.read_soc import read_sdr as read_sdr
from .core.readers.read_soc import read_soc as read_soc
from .core.readers.read_spc import read_spc as read_spc
from .core.readers.read_wire import read_wdf as read_wdf
from .core.readers.read_wire import read_wire as read_wire
from .core.readers.read_zip import read_zip as read_zip
from .core.units import DimensionalityError as DimensionalityError
from .core.units import Quantity as Quantity
from .core.units import Unit as Unit
from .core.units import ur as ur
from .core.writers.exporter import write as write
from .core.writers.write_csv import write_csv as write_csv
from .core.writers.write_jcamp import write_jcamp as write_jcamp
from .core.writers.write_matlab import write_mat as write_mat
from .core.writers.write_matlab import write_matlab as write_matlab
from .plotting.composite.parity import plot_parity as plot_parity
from .plotting.composite.plotbaseline import plot_baseline as plot_baseline
from .plotting.composite.plotmerit import plot_compare as plot_compare
from .plotting.composite.plotmerit import plot_merit as plot_merit
from .plotting.composite.plotscore import plot_score as plot_score
from .plotting.composite.plotscree import plot_scree as plot_scree
from .plotting.dispatcher import plot as plot
from .plotting.multiplot import multiplot as multiplot
from .plotting.multiplot import multiplot_contour as multiplot_contour
from .plotting.multiplot import multiplot_contourf as multiplot_contourf
from .plotting.multiplot import multiplot_lines as multiplot_lines
from .plotting.multiplot import multiplot_scatter as multiplot_scatter
from .plotting.multiplot import multiplot_with_transposed as multiplot_with_transposed
from .plotting.multiplot import plot_with_transposed as plot_with_transposed
from .plotting.plot1d import plot_1D as plot_1D
from .plotting.plot1d import plot_bar as plot_bar
from .plotting.plot1d import plot_multiple as plot_multiple
from .plotting.plot1d import plot_pen as plot_pen
from .plotting.plot1d import plot_scatter as plot_scatter
from .plotting.plot1d import plot_scatter_pen as plot_scatter_pen
from .plotting.plot2d import plot_2D as plot_2D
from .plotting.plot2d import plot_contour as plot_contour
from .plotting.plot2d import plot_contourf as plot_contourf
from .plotting.plot2d import plot_image as plot_image
from .plotting.plot2d import plot_lines as plot_lines
from .plotting.plot2d import plot_map as plot_map
from .plotting.plot2d import plot_stack as plot_stack
from .plotting.plot3d import plot_3D as plot_3D
from .plotting.plot3d import plot_surface as plot_surface
from .plotting.plot3d import plot_waterfall as plot_waterfall
from .plotting.profile import delete_plot_profile as delete_plot_profile
from .plotting.profile import get_plot_profile as get_plot_profile
from .plotting.profile import list_plot_profiles as list_plot_profiles
from .plotting.profile import save_plot_profile as save_plot_profile
from .plotting.profile import set_plot_profile as set_plot_profile
from .processing.alignment.align import align as align
from .processing.baselineprocessing.baselineprocessing import Baseline as Baseline
from .processing.baselineprocessing.baselineprocessing import asls as asls
from .processing.baselineprocessing.baselineprocessing import basc as basc
from .processing.baselineprocessing.baselineprocessing import detrend as detrend
from .processing.baselineprocessing.baselineprocessing import (
    get_baseline as get_baseline,
)
from .processing.baselineprocessing.baselineprocessing import lls as lls
from .processing.baselineprocessing.baselineprocessing import lls_inv as lls_inv
from .processing.baselineprocessing.baselineprocessing import rubberband as rubberband
from .processing.baselineprocessing.baselineprocessing import snip as snip
from .processing.fft.apodization import bartlett as bartlett
from .processing.fft.apodization import blackmanharris as blackmanharris
from .processing.fft.apodization import em as em
from .processing.fft.apodization import general_hamming as general_hamming
from .processing.fft.apodization import gm as gm
from .processing.fft.apodization import hamming as hamming
from .processing.fft.apodization import hann as hann
from .processing.fft.apodization import qsin as qsin
from .processing.fft.apodization import sine as sine
from .processing.fft.apodization import sinm as sinm
from .processing.fft.apodization import sp as sp
from .processing.fft.apodization import triang as triang
from .processing.fft.fft import fft as fft
from .processing.fft.fft import ht as ht
from .processing.fft.fft import ifft as ifft
from .processing.fft.fft import irfft as irfft
from .processing.fft.fft import mc as mc
from .processing.fft.fft import ps as ps
from .processing.fft.fft import rfft as rfft
from .processing.fft.phasing import pk as pk
from .processing.fft.phasing import pk_exp as pk_exp
from .processing.fft.shift import cs as cs
from .processing.fft.shift import dc as dc
from .processing.fft.shift import fsh as fsh
from .processing.fft.shift import fsh2 as fsh2
from .processing.fft.shift import ls as ls
from .processing.fft.shift import roll as roll
from .processing.fft.shift import rs as rs
from .processing.fft.zero_filling import zf as zf
from .processing.fft.zero_filling import zf_auto as zf_auto
from .processing.fft.zero_filling import zf_double as zf_double
from .processing.fft.zero_filling import zf_size as zf_size
from .processing.filter.comparison import SmoothingComparison as SmoothingComparison
from .processing.filter.comparison import compare_smoothing as compare_smoothing
from .processing.filter.denoise import denoise as denoise
from .processing.filter.denoise import despike as despike
from .processing.filter.filter import Filter as Filter
from .processing.filter.filter import differentiate as differentiate
from .processing.filter.filter import savgol as savgol
from .processing.filter.filter import savgol_filter as savgol_filter
from .processing.filter.filter import smooth as smooth
from .processing.filter.filter import whittaker as whittaker
from .processing.interpolation.interpolate import interpolate as interpolate
from .processing.psd.psd import PSD as PSD
from .processing.psd.psd import PSDResult as PSDResult
from .processing.transformation.autosub import autosub as autosub
from .processing.transformation.concatenate import concatenate as concatenate
from .processing.transformation.concatenate import stack as stack
from .processing.transformation.npy import dot as dot
from .processing.transformation.preprocessing import autoscale as autoscale
from .processing.transformation.preprocessing import center as center
from .processing.transformation.preprocessing import log_transform as log_transform
from .processing.transformation.preprocessing import msc as msc
from .processing.transformation.preprocessing import normalize as normalize
from .processing.transformation.preprocessing import pareto_scale as pareto_scale
from .processing.transformation.preprocessing import range_scale as range_scale
from .processing.transformation.preprocessing import robust_scale as robust_scale
from .processing.transformation.preprocessing import snv as snv
from .processing.transformation.preprocessing_transformers import (
    AutoscaleTransformer as AutoscaleTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    BasePreprocessor as BasePreprocessor,
)
from .processing.transformation.preprocessing_transformers import (
    CenterTransformer as CenterTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    LogTransformer as LogTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    MSCTransformer as MSCTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    NormalizeTransformer as NormalizeTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    ParetoScaleTransformer as ParetoScaleTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    RangeScaleTransformer as RangeScaleTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    RobustScaleTransformer as RobustScaleTransformer,
)
from .processing.transformation.preprocessing_transformers import (
    SNVTransformer as SNVTransformer,
)
from .processing.transformation.spectral_transformers import (
    SavGolTransformer as SavGolTransformer,
)
from .processing.transformation.spectral_transformers import (
    SpectralWindowTransformer as SpectralWindowTransformer,
)
from .utils.colors import NBlack as NBlack
from .utils.colors import NBlue as NBlue
from .utils.colors import NGreen as NGreen
from .utils.colors import NRed as NRed
from .utils.constants import DEFAULT_DIM_NAME as DEFAULT_DIM_NAME
from .utils.constants import EPSILON as EPSILON
from .utils.constants import INPLACE as INPLACE
from .utils.constants import MASKED as MASKED
from .utils.constants import MaskedArray as MaskedArray
from .utils.constants import MaskedConstant as MaskedConstant
from .utils.constants import NOMASK as NOMASK
from .utils.constants import TYPE_BOOL as TYPE_BOOL
from .utils.constants import TYPE_COMPLEX as TYPE_COMPLEX
from .utils.constants import TYPE_FLOAT as TYPE_FLOAT
from .utils.constants import TYPE_INTEGER as TYPE_INTEGER
from .utils.file import pathclean as pathclean
from .utils.meta import Meta as Meta
from .utils.mplutils import close as close
from .utils.mplutils import show as show
from .utils.mplutils import subplots as subplots
from .utils.objects import Adict as Adict
from .utils.objects import OrderedSet as OrderedSet
from .utils.objects import ReadOnlyDict as ReadOnlyDict
from .utils.objects import ScpObjectList as ScpObjectList
from .utils.persistence import migrate_legacy_file as migrate_legacy_file
from .utils.show_versions import show_versions as show_versions
from .utils.timeutils import timeit as timeit

is_units_compatible = NDDataset.is_units_compatible
ito = NDDataset.ito
ito_base_units = NDDataset.ito_base_units
ito_reduced_units = NDDataset.ito_reduced_units
remove_masks = NDDataset.remove_masks
reshape = NDDataset.reshape
set_complex = NDDataset.set_complex
sort = NDDataset.sort
squeeze = NDDataset.squeeze
swapdims = NDDataset.swapdims
take = NDDataset.take
to = NDDataset.to
to_array = NDDataset.to_array
to_base_units = NDDataset.to_base_units
to_netcdf = NDDataset.to_netcdf
to_reduced_units = NDDataset.to_reduced_units
to_xarray = NDDataset.to_xarray
transpose = NDDataset.transpose

from spectrochempy_carroucell import _namespace as carroucell  # type: ignore[import-not-found]
from spectrochempy_iris import _namespace as iris  # type: ignore[import-not-found]
from spectrochempy_nmr import _namespace as nmr  # type: ignore[import-not-found]
from spectrochempy_perkinelmer import _namespace as perkinelmer  # type: ignore[import-not-found]
from spectrochempy_tensor import _namespace as tensor  # type: ignore[import-not-found]
