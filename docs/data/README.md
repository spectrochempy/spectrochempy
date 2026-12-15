# Documentation data

Public inputs for the tutorials and galleries use the same paths as the
`testdata/` directory in
[spectrochempy_data](https://github.com/spectrochempy/spectrochempy_data).

## Data credits

| Files or dataset | Source and credits |
| --- | --- |
| Renishaw WDF files in `ramandata/wire/` | [py-wdf-reader](https://github.com/alchem0x2A/py-wdf-reader), MIT licence |
| Raman modulation-excitation series | [Hoyer and Hess — source, authors and licence](ramandata/hoyer_hess_2024/README.md) |
| HDPE Raman reference | [OpenSpecy — source, attribution and licence](ramandata/openspecy/README.md) |
| D-silicalite 2D-IR spectrum | [Donaldson, Hawkins & Howe — source and licence](irdata/2dir/README.md) |

Other inputs come from
[spectrochempy_data](https://github.com/spectrochempy/spectrochempy_data)
at the revision in [the manifest](manifest.json). Existing per-directory
notices apply to their respective data.

## Fixture verification

[The manifest](manifest.json) records the source revision, size and SHA-256
of each fixture. The build verifies these values before execution.
See the [documentation contributor guide](../sources/devguide/contributing_documentation.rst)
for fixture updates and separate Corn configuration. These files are excluded
from the Python wheel and source distribution.
