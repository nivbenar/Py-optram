# API reference

The functions below are exported at the top level of `pyoptram`.

## Credentials and acquisition

### `store_cdse_credentials(client_id=None, client_secret=None)`

Stores CDSE OAuth credentials in platform-specific local storage. If either
argument is omitted, `OAUTH_CLIENTID` and `OAUTH_SECRET` are read from the
environment. Returns `None`.

```python
from pyoptram import store_cdse_credentials

store_cdse_credentials("client-id", "client-secret")
```

### `store_cdse_credentials_from_file(path)`

Reads one CSV record with `clientid` and `secret` columns and stores it. The
main parameter is `path`, the CSV path. Returns `None` and raises `ValueError`
for an invalid file.

### `retrieve_cdse_credentials()`

Reads stored CDSE credentials. Returns a `dict` with `clientid` and `secret`,
or `None` when usable credentials are unavailable.

### `get_cdse_token(client_id, client_secret)`

Requests a CDSE access token using OAuth client credentials. Returns the token
string and raises `requests.HTTPError` when authentication fails.

### `acquire_optram_inputs(aoi, from_date, to_date, output_dir, ...)`

Searches and downloads Sentinel-2 VI and STR inputs from Copernicus Data
Space. Main parameters are a Polygon or MultiPolygon GeoPandas `aoi`, an
`YYYY-MM-DD` date range, `output_dir`, and optional `veg_index`, `swir_band`,
`max_cloud`, `resolution`, `tile`, `period`, and `scl_mask` settings. Returns
a dictionary containing lists for the selected VI, `STR`, optional `BOA`, and
`scenes`.

```python
from pyoptram import acquire_optram_inputs

acquired = acquire_optram_inputs(aoi, "2024-01-01", "2024-03-31", "data/s2")
```

## Workflow and tables

### `optram(aoi, from_date, to_date, s2_output_dir=None, data_output_dir=None)`

Runs the supported acquisition-to-fitting workflow: acquisition, VI-STR table
construction, and wet/dry edge fitting. Returns a one-row pandas DataFrame of
wet and dry RMSE values. It does not calculate soil moisture.

### `optram_ndvi_str(ndvi_paths, str_paths, output_parquet=None, ...)`

Pairs VI and STR raster pixels into a filtered pandas DataFrame. Main
parameters are the VI and STR paths, optional `output_parquet`, `features`,
`rm_low_vi`, `rm_hi_str`, `max_tbl_size`, `max_rows`, and `random_state`.
Returns the paired DataFrame.

```python
table = optram_ndvi_str(ndvi_paths, str_paths, max_rows=250_000)
```

### `optram_wetdry_coefficients(full_df, output_dir=None, ...)`

Extracts and fits wet and dry edges from a VI-STR DataFrame. Main parameters
are `full_df`, `method` (`linear`, `exponential`, or `polynomial`), `vi_step`,
quantiles, and `return_outputs`. Returns the RMSE DataFrame, or
`(rmse_df, coeffs_df, edges_df)` when `return_outputs=True`.

### `optram_options(opt_name=None, opt_value=..., show_opts=False, reset=False)`

Displays, updates, or resets the implemented session options. Returns a copy
of the current options dictionary.

## Transformations

### `calculate_vi(img_stack, veg_index=..., redband=4, greenband=3, blueband=2, nirband=5, scale_factor=32768)`

Calculates a vegetation index from a band-first array. Supported indices are
`NDVI`, `SAVI`, `MSAVI`, `CI`, and `BSCI`. Returns a NumPy array with the
input spatial shape.

### `calculate_str(swir)`

Calculates SWIR Transformed Reflectance from scaled SWIR values. Returns a
NumPy array; non-positive or invalid inputs produce `NaN`.

```python
import numpy as np

from pyoptram import calculate_str

str_values = calculate_str(np.array([0.2, 0.3]))
```

### `optram_calculate_str(boa_dir, str_dir=None, swir_band=...)`

Creates one-band STR GeoTIFFs from `BOA_*.tif` files in `boa_dir`. `str_dir`
sets the output directory and `swir_band` selects band 11 or 12. Returns a
list of written paths, or `None` when no matching inputs exist.

## Soil moisture and plots

### `calculate_soil_moisture(vi, str_array, coefficients, method=..., porosity=..., clip=False)`

Calculates volumetric soil moisture from equal-shaped VI and STR arrays and
fitted wet/dry coefficients. Returns a float32 NumPy array. `coefficients`
may be the native dictionary/DataFrame format or a supported coefficient file.

### `optram_calculate_soil_moisture(vi_paths, str_paths, coefficients, output_dir, ...)`

Calculates and writes soil-moisture GeoTIFFs for paired VI and STR paths.
Returns a list of written raster paths. `porosity` controls the multiplier and
`clip=True` bounds finite output to `[0, porosity]`.

### `plot_vi_str_cloud(full_df, edges_df, ..., ax=None, output_path=None)`

Plots VI-STR points with fitted wet and dry edges. Returns a Matplotlib Axes.
If `output_path` is supplied, the figure is also written to that path.
