"""Reading order for examples within scientific gallery sections."""

from pathlib import Path

from sphinx_gallery.sorting import FileNameSortKey


class GalleryExampleSortKey(FileNameSortKey):
    orders = {
        "denoising": (
            "plot_denoising.py",
            "plot_despike.py",
            "plot_despike_diagnostics.py",
        ),
        "transformations": (
            "plot_masking_transpose_units.py",
            "plot_align_coordinates.py",
            "plot_preprocessing.py",
            "plot_transformers_sklearn.py",
            "plot_markdown_report.py",
        ),
        "d_plotting": (
            "plot_plotting.py",
            "plot_plot_types.py",
            "plot_plot_multiple.py",
            "plot_styles.py",
            "plot_1d_options.py",
            "plot_2d_projections.py",
        ),
        "a_decomposition": (
            "plot_pca_iris.py",
            "plot_pca_spec.py",
            "plot_efa.py",
            "plot_efa_keller_massart.py",
            "plot_simplisma.py",
            "plot_mcrals_chrom1.py",
            "plot_mcrals_kinetics.py",
            "plot_varpro_kinetics.py",
            "plot_mcrals_fixed_references.py",
            "plot_fast_ica.py",
            "plot_nmf.py",
        ),
        "b_crossdecomposition": (
            "plot_pls.py",
            "plot_cross_validation.py",
            "plot_pls_pipeline.py",
        ),
        "d_peak_analysis": (
            "plot_peak_finding.py",
            "plot_peak_finding_2d_ir.py",
            "plot_peak_integration.py",
            "plot_region_integration_2d.py",
            "plot_2d_cos_ir.py",
        ),
    }

    def __call__(self, filename):
        order = self.orders.get(Path(self.src_dir).name, ())
        rank = order.index(filename) if filename in order else len(order)
        return rank, super().__call__(filename)
