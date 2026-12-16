# Methodology and scope

## What OPTRAM is

OPTRAM relates a vegetation index (VI) to SWIR Transformed Reflectance (STR)
for image pixels. A collection of VI-STR observations forms a point cloud;
the wet and dry boundaries of that cloud are fitted as a trapezoid.

## How pyoptram uses VI and STR

For CDSE acquisition, `pyoptram` requests a supported Sentinel-2 vegetation
index (NDVI, SAVI, or MSAVI) and a SWIR product. The package can also calculate
vegetation indices and STR locally. `calculate_str()` uses the implemented
transformation

```text
STR = (1 - SWIR)^2 / (2 * SWIR)
```

The VI and STR rasters are paired into a table of valid pixels. Optional
quality filters, feature labels, and table-size limits are applied during this
step.

## Workflow and outputs

The supported high-level workflow is:

1. Validate a Polygon or MultiPolygon GeoPandas area of interest and date range.
2. Search Copernicus Data Space and download VI and STR inputs.
3. Build the paired VI-STR pixel table.
4. Estimate wet and dry edge points and fit the selected edge model.
5. Return wet/dry RMSE values and optionally write coefficient, edge, table,
   and plot files.
6. Use the fitted coefficients with VI and STR arrays or raster pairs to
   calculate soil-moisture outputs.

The `optram()` wrapper performs steps 1–5. Soil moisture is calculated through
`calculate_soil_moisture()` or
`optram_calculate_soil_moisture()`.

## Scientific reference

The project is developed for behavioral compatibility with
[rOPTRAM](https://github.com/ropensci/rOPTRAM), which is the scientific and
implementation reference currently cited in this repository.

## Scope and limitations

- The high-level acquisition workflow supports the Copernicus Data Space path;
  the optional openEO workflow is not implemented.
- `optram()` fits the trapezoid and returns RMSE; it does not calculate soil
  moisture automatically.
- CDSE acquisition supports NDVI, SAVI, and MSAVI. Local vegetation-index
  calculation additionally supports CI and BSCI.
- The implementation aims for behavioral compatibility with rOPTRAM but does
  not claim complete feature parity. Known differences are documented in the
  [user guide](user-guide.md).
