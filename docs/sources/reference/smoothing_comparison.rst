Smoothing comparisons
=====================

``scp.compare_smoothing(spectrum, filters, reference=reference)`` applies named
``Filter`` configurations to owned copies. Display the returned comparison
for a native table, or select a method with ``comparison.select("Gaussian")``.
``comparison.rows[0]`` also displays as a table. Iterate over ``comparison``
or inspect ``comparison.trials`` for each label, configuration, output spectrum,
precise metrics and reasons. ``to_dict()`` returns detached metric records;
``history_entries`` retains source/reference histories and the comparison setup.

The raw spectrum is included as the first control. Reference and source must
share the physical grid; compatible declared units are converted on copies,
without interpolation. Unknown units are not interpreted as dimensionless.
Without a reference, error metrics are explicitly unavailable. No filter,
window, peak correspondence or best method is chosen automatically.

The default RMSE is the equally weighted RMS residual over jointly unmasked
samples. ``baseline_regions`` and ``edge_regions`` are explicit physical bounds;
their unions define residual RMS metrics without double counting overlaps.
A nonfinite unmasked residual or an empty support makes that metric unavailable.
``peak_regions`` compares the sampled maxima inside each window, using the
existing characterization engine for positions, heights and interpolated FWHM.
Each reported error is the largest absolute difference across all windows.
An unavailable width in any window keeps the entire width-error metric
unavailable, rather than silently dropping that peak.

Filter validation errors keep their existing exception semantics. Classified
floating-point and linear-algebra failures retain an unavailable trial. Masks,
filter boundary rules and physical interpretation are those of the existing
engines. Lower residual errors do not establish preservation of scientific
features. See the executable smoothing comparison gallery for two noise levels
and the retained spectra.
