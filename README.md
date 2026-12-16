# pyoptram

`pyoptram` is a Python implementation of the OPTRAM soil-moisture workflow.
It supports Sentinel-2 acquisition, VI-STR table construction, wet/dry
trapezoid fitting, and soil-moisture calculation.

## Installation

```bash
pip install pyoptram
```

## Prerequisites

- Python 3.11, 3.12, or 3.13.
- A GeoPandas `GeoDataFrame` when using the acquisition workflow.
- Copernicus Data Space credentials for Sentinel-2 acquisition.

The package installs its Python runtime dependencies with pip. Credentials can
be stored with `store_cdse_credentials()` or
`store_cdse_credentials_from_file()`.

## Main functions

- `optram()` - acquire inputs, build a VI-STR table, and fit wet/dry edges.
- `acquire_optram_inputs()` - acquire Sentinel-2 VI and STR inputs.
- `optram_ndvi_str()` - build a paired VI-STR pixel table.
- `optram_wetdry_coefficients()` - fit wet and dry trapezoid coefficients.
- `optram_calculate_soil_moisture()` - calculate soil-moisture rasters.
- `calculate_vi()` and `calculate_str()` - calculate local vegetation and STR
  transforms.
- `optram_options()` and `plot_vi_str_cloud()` - manage options and plot
  VI-STR data.

`optram()` returns fitting RMSE values; use
`optram_calculate_soil_moisture()` for soil-moisture rasters.

## Quick example

This local calculation needs no remote data or credentials:

```python
import numpy as np

from pyoptram import calculate_vi

# Band-first array; red is band 4 and NIR is band 5 by default.
img_stack = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]],
    [[9, 10], [11, 12]],
    [[100, 200], [150, 250]],
    [[400, 300], [500, 600]],
], dtype=float)
ndvi = calculate_vi(img_stack, veg_index="NDVI")
print(ndvi.shape)
```

## Scientific references

pyoptram is developed for behavioral compatibility with
[rOPTRAM](https://github.com/ropensci/rOPTRAM).

## License and contributing

- [MIT License](LICENSE)
- [Repository](https://github.com/nivbenar/Py-optram)
- [Documentation](https://github.com/nivbenar/Py-optram/blob/main/docs/user-guide.md)
- [API reference](https://github.com/nivbenar/Py-optram/blob/main/docs/api.md)
- [Methodology](https://github.com/nivbenar/Py-optram/blob/main/docs/methodology.md)
- [Contributing guide](CONTRIBUTING.md)
