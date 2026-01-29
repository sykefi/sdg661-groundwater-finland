# Data Directory

This directory contains input and derived datasets used in the SDG 6.6.1
groundwater storage analysis for Finland.

The datasets are provided to support transparency, reproducibility,
and demonstration of the analysis workflow.

---

## wsfs_simulations/

### File: `wsfs_total_gw_storage_mm_fi.csv`

Derived groundwater storage time series from the WSFS-O hydrological model.

| Column | Description |
|--------|-------------|
| `Date` | Date (YYYY-MM-DD) |
| `total_gw_storage_mm` | Groundwater storage relative to August 1961 baseline (mm) |

**Data type:**  
Derived model output (post-processed).

**Notes:**  
Values represent anomalies relative to a fixed baseline period and are
intended for long-term trend and variability analysis.

---

## grace-vs-wsfs/

### File: `finland_grace_data.csv`

| Column | Description |
|--------|-------------|
| `date` | Date (YYYY-MM-DD) |
| `water_thickness` | GRACE total water storage anomaly (cm) |

**Data type:**  
Processed satellite-derived product.

---

### File: `wsfs_all_storages_cm.csv`

| Column | Description |
|--------|-------------|
| `date` | Date (YYYY-MM-DD) |
| `all_storages_cm` | Total water storage from WSFS model (cm) |

**Data type:**  
Derived model output.

---

### File: `wsfs_upper_and_lower_storage_cm.csv` (optional)

| Column | Description |
|--------|-------------|
| `date` | Date (YYYY-MM-DD) |
| `upper_and_lower_storage_cm` | Groundwater storage (cm) |

**Data type:**  
Derived model output.

---

## Sources

- **WSFS-O hydrological model**  
  Finnish Environment Institute (SYKE)

- **GRACE / GRACE-FO**  
  NASA Jet Propulsion Laboratory (JPL)  
  Mascon RL06.3 product accessed via Google Earth Engine

---

## Data usage and redistribution

- WSFS datasets are derived products generated within this project
  for research and reporting purposes.

- GRACE data are based on publicly available satellite products;
  users must cite the original data providers when using these data.

- The datasets included here are provided for **scientific transparency
  and reproducibility only** and should not be interpreted as official
  operational products.

---

## Reproducibility

All datasets in this directory can be regenerated using the analysis
scripts provided in this repository:

- `a04_wsfs_simulations/`
- `a05_grace_vs_wsfs/`

Users are encouraged to regenerate the data when applying the workflow
to updated model simulations or newer GRACE releases.
