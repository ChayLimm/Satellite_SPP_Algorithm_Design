# Satellite SPP Algorithm Design — Walk Dataset

GNSS data collected while walking, recorded with a u-blox ZED-F9P receiver, for testing a
Single Point Positioning (SPP) algorithm.

## Contents (`collecteded_data_walk/`)

| File | Description |
|------|-------------|
| `f9p_*.ubx` | Raw u-blox UBX logs, split into ~2.5-minute chunks (named `f9p_YYYYMMDD_HHMMSS_micro.ubx`) |
| `f9p_collected_walk.obs` | RINEX 3.04 mixed observation file (converted with RTKLIB `convbin` 2.4.3) |
| `f9p_collected_walk.nav` | RINEX navigation (broadcast ephemeris) file |
| `spp_basic_results.csv` | Epoch-by-epoch SPP solution output |

## Session details

- **Date:** 2026-12-12
- **Time span (GPS time):** 07:15:01 – 08:16:15
- **Constellations:** GPS, GLONASS, Galileo, QZSS, SBAS, BeiDou
- **Signals:** dual-frequency (e.g. GPS L1C/L2, Galileo E1/E5b, BeiDou B1I/B2I)
- **Approx. position (ECEF, m):** X = -2321201.84, Y = 5391597.93, Z = 2486436.16

## `spp_basic_results.csv` columns

| Column | Meaning |
|--------|---------|
| `gps_time` | Epoch (YYYY MM DD hh mm ss, GPS time) |
| `lat`, `lon`, `height_m` | Geodetic position (deg, deg, m) |
| `X`, `Y`, `Z` | ECEF position (m) |
| `satellites` | Number of satellites used |
| `PDOP` | Position dilution of precision |
| `worst_satellite` | Satellite with the largest residual |
| `worst_residual_m` | Largest pseudorange residual (m) |

Empty position fields mean too few satellites were available to solve that epoch.

## Regenerating RINEX from UBX

```bash
convbin -r ubx -o f9p_collected_walk.obs -n f9p_collected_walk.nav f9p_*.ubx
```
