# NISAR RSLC support

Install the companion `xarray-nisar` reader from its private repository at the
chosen release/commit, then install this xsar branch in the same environment.
The `NISAR` extra declares the companion dependency but does not configure
private Git hosting or a package index.

```python
import xsar

meta = xsar.NisarMeta("NISAR_DS:/data/NISAR_L1_PR_RSLC_example.h5:B")
obj = xsar.NisarDataset(meta, chunks={"line": 4096, "sample": 4096})
ds = obj.dataset

# Or let xsar select frequency A when present, otherwise B:
ds = xsar.open_dataset("/data/NISAR_L1_PR_RSLC_example.h5")
tree = xsar.open_datatree("/data/NISAR_L1_PR_RSLC_example.h5")
```

RSLC reads support native complex samples (`resolution=None`) and coarser
metre postings such as `resolution="100m"`. Coarser products average calibrated
linear intensities over valid native samples; opposite complex phases never
cancel. Look factors are rounded using scene-center along-track/ground-range
spacings, so effective posting is approximate and the factors are recorded.
Incomplete edge blocks are trimmed, `valid_mask` requires at least half the
native pixels valid, and the resampled `digital_number` is RMS amplitude with
no retained phase. Native complex samples remain available at full resolution. The reader selects one frequency
at a time. HDF5 digital numbers, interpolated geolocation, LUTs and calibration
outputs remain lazy. `valid_mask` indicates invalid samples; calibration output
is not automatically masked. `sigma0` and `gamma0` subtract noise without clipping
negative values; `sigma0_raw` and `gamma0_raw` retain the calibrated signal.

The supplied calibration convention is `sigma0_raw = abs(DN)**2 / sigma0_lut**2`
and `nesz = noise_lut / sigma0_lut**2`. Synthetic tests check the implementation
of these formulas; real-product validation remains required for the supported
processing baselines. Annotation geolocation currently requires EPSG:4326.

Use `skip_variables=["land_mask"]` to avoid land-mask loading where the configured
land-mask source is unavailable. Other missions do not require `xarray-nisar`:
the optional reader import occurs when constructing `NisarMeta`.

Tests with small generated HDF5 products are in `test/test_nisar.py`. The real
product tests live in the companion reader and use `NISAR_TEST_RSLC`.

This branch preserves local commit `d1b1571` and the additional BIOMASS change,
then integrates upstream `umr-lops/xsar/main` at
`ae3149e4c6850a927017360b091c941cac4a80b6`. NISAR geolocation, footprints and affine
transforms follow upstream's continuous-longitude convention across the
antimeridian. Upstream no longer configures a default Cartopy land mask: set a
land-mask source explicitly or skip `land_mask` as shown above. The configured
OSM/shapefile path must be readable by the runtime.
