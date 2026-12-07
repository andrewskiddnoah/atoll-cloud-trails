# Atoll cloud trails

Analysis code for *Low coral atolls make their own afternoon cloud trails* (Andrews-Kidd, submitted to *Geophysical Research Letters*).
Code archive: 10.5281/zenodo.24938682 · Data archive: 10.5281/zenodo.24938812

## Files

- Sites and geometry: `make_sites.py`, `04_neighbour_flags.py`, `site_prep.py`. Winds: `05_era5_timeseries.py` (ERA5, Copernicus Climate Data Store).
- Imagery: `ee_slots.py` on Google Earth Engine (GOES-17/18 ABI full disk), parsed by `parse_slots.py`. Shared code: `cloudtrail_index.py`, `cloudtrail_boxes.py`, `numpy_boxes.py`, `goes_export.py`, `ee_boxes.py`.
- Validation: `07_bermuda_reproduction.py`, `07b_bermuda_diagnostics.py`, `ee_calibration.py`, `09_calibrate.py`.
- Analysis: `08_trail_index.py`, `10_phaseD.py` (pilot), `11_phaseE.py` (main tests and replication), `fig6_by_year.py`, `paper_figures.py` (Figures 1–3 and S1–S2 of the paper).

## Reproduce the results

Download the data archive and unzip it next to this folder (`tables_slots/`, `scenes/`, `results/`, `out/`, `ext/ne/`). Then:

```
python 11_phaseE.py tables_slots scenes out/sites.csv results/calibration.json out results run/phaseE --ne-dir ext/ne
python 11_phaseE.py tables_slots scenes out/sites.csv results/calibration.json out results run/replication \
    --years 2019,2020,2021,2024,2025 --confirm-from run/phaseE/phaseE_results.json --label confirmatory --ne-dir ext/ne
python paper_figures.py --phase-e run/phaseE --replication run/replication --geometry out --ne ext/ne --results results --out figures
```

The outputs match `results/rerun/` in the data archive value for value. `04_neighbour_flags.py` reads `out/atoll_land_simplified.gpkg` from the data archive; building that file from the raw atoll maps (Burnett, 2025, https://doi.org/10.5061/dryad.0k6djhb7x) used a loader from an earlier project that is not included.

Python ≥ 3.11 with the packages in `requirements.txt`; `earthengine-api` and `cdsapi` are needed only to repeat the exports.

## Licence and citation

Code: MIT licence. Data: CC BY 4.0; generated using Copernicus Climate Change Service information. Please cite the paper and the code archive (see `CITATION.cff`).

## Glossary

| Term                               | Meaning                                                                                                                                                                                        |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Cloud trail                        | A band of cumulus that forms over a sunlit island and streams downwind.                                                                                                                        |
| Boxes U, N, M                      | Upwind (30–10 km), near-downwind (0–20 km) and mid-downwind (20–50 km) boxes, rotated with each scene's wind. Region C, a 25 km circle around the site, flags scenes already covered by cloud. |
| e                                  | Downwind cloud fraction (N and M, area-weighted) minus upwind (U) cloud fraction in one scene.                                                                                                 |
| Trail index (TI)                   | Mean e at 13–16 LST minus mean e at 06–08 LST for one site.                                                                                                                                    |
| Ghost atoll                        | An empty-ocean site given a real atoll's box geometry; ghosts give the null distribution of TI.                                                                                                |
| Trail-maker                        | An atoll whose TI exceeds the 95th percentile of ghost TIs.                                                                                                                                    |
| A*                                 | Land area at which the segmented fit of TI against log₁₀ area starts to rise.                                                                                                                  |
| Fetch (L)                          | Distance the wind travels over an atoll's land for a given wind direction.                                                                                                                     |
| Per-parcel warming / total heating | Trails set by heating along each air parcel's path (rise with fetch) / by the island's total heat input (independent of fetch).                                                                |
| LST, VZA                           | Local solar time; satellite view zenith angle.                                                                                                                                                 |
