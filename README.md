# SDG 6.6.1 Groundwater Analysis – Finland

Analysis tools supporting Finland’s groundwater-related ecosystem assessment in Finland under
UN Sustainable Development Goal (SDG) 6.6.1, integrating WSFS-O
hydrological model simulations with GRACE/GRACE-FO satellite-based
total water storage observations.

The repository provides a transparent and reproducible workflow for
evaluating groundwater storage variability, long-term trends, and
satellite–model consistency.

---

## Overview

| Module | Description | Output |
|--------|-------------|--------|
| `a04_wsfs_simulations` | WSFS-O groundwater storage trend analysis | Interactive HTML dashboard |
| `a05_grace_vs_wsfs` | GRACE satellite vs WSFS model validation | Validation dashboard and statistics |

---

## Quick Start

```bash
# Clone repository
git clone https://github.com/sykefi/sdg661-groundwater-finland.git
cd sdg661-groundwater-finland
pip install -r requirements.txt
```

---

## Running the Analyses

### A04: WSFS Groundwater Simulations

```bash
python -m a04_wsfs_simulations.wsfs_gw_storage_simulations_fi
```

**Output:** `results/a04_wsfs_simulations/`
| File | Description |
|------|-------------|
| `finland_wsfs_total_gw_storage_dashboard_2.html` | Interactive dashboard with trend analysis, decadal comparison, and SDG 6.6.1 indicator |

### A05: GRACE vs WSFS Validation

```bash
python -m a05_grace_vs_wsfs.grace_vs_wsfs_fi_tws_mk
```

**Output:** `results/a05_grace_vs_wsfs/`
| File | Description |
|------|-------------|
| `grace_vs_wsfs_dashboard.html` | Interactive validation dashboard |
| `validation_results.json` | Statistical metrics (correlation, RMSE, bias, trends) |
| `grace_processed.csv` | Processed GRACE TWS anomalies |
| `model_tws_anomalies.csv` | WSFS total water storage anomalies |
| `model_gw_anomalies.csv` | WSFS groundwater anomalies |
| `grace_vs_wsfs.log` | Processing log |

## Input Data

Data is provided in `data/raw/`:

```
data/raw/
├── wsfs_simulations/
│   └── wsfs_total_gw_storage_mm_fi.csv      # WSFS groundwater storage (mm)
└── grace-vs-wsfs/
    ├── finland_grace_data.csv               # GRACE TWS anomalies (cm)
    ├── wsfs_all_storages_cm.csv             # WSFS total water storage (cm)
    └── wsfs_upper_and_lower_storage_cm.csv  # WSFS groundwater storage (cm)
```

### Data Sources

- **WSFS-O**: Finnish Environment Institute (SYKE) operational hydrological model
- **GRACE**: NASA GRACE/GRACE-FO Mascon RL06.3 (JPL) via Google Earth Engine

## Methods

### Trend Analysis (a04)
- Mann-Kendall test for monotonic trend detection
- Sen's slope for robust trend magnitude
- Decadal and seasonal decomposition
- SDG 6.6.1 indicator calculation

### Validation (a05)
- Pearson correlation and R²
- RMSE and bias
- Rolling 12-month correlation
- Seasonal performance breakdown
- Hamed-Rao modified Mann-Kendall trend test

## Project Structure

```
sdg661-groundwater-finland/
├── config/
│   └── project_paths.yaml       # Path configuration
├── shared/
│   ├── __init__.py
│   └── config.py                # Configuration loader
├── a04_wsfs_simulations/
│   ├── __init__.py
│   └── wsfs_gw_storage_simulations_fi.py
├── a05_grace_vs_wsfs/
│   ├── __init__.py
│   └── grace_vs_wsfs_fi_tws_mk.py
├── data/raw/                    # Input data
├── results/                     # Generated outputs
├── requirements.txt
└── README.md
```

## Configuration

Default paths work out of the box. For custom paths, create `config/project_paths.local.yaml`:

```yaml
inputs:
  wsfs_simulations_dir: "/your/custom/input/path"
outputs:
  wsfs_simulations_dir: "/your/custom/output/path"
```

## Example Outputs

The `results/` directory includes pre-generated HTML dashboards:

| Dashboard | Description |
|-----------|-------------|
| [WSFS Groundwater Dashboard](https://sykefi.github.io/sdg661-groundwater-finland/results/a04_wsfs_simulations/finland_wsfs_total_gw_storage_dashboard_2.html) | Trend analysis, decadal comparison, SDG 6.6.1 indicator |
| [GRACE vs WSFS Validation](https://sykefi.github.io/sdg661-groundwater-finland/results/a05_grace_vs_wsfs/grace_vs_wsfs_dashboard.html) | Satellite validation dashboard |

Running the scripts locally will regenerate all outputs (dashboards, CSVs, JSONs, logs).

## Intended Use and Disclaimer

This repository is provided for research, methodological development,
and transparency of SDG-related groundwater analysis workflows.

It does not represent an official national SDG 6.6.1 indicator
submission or operational reporting product.

All interpretations derived from the analyses are the responsibility
of the user.

## Citation

If you use this repository in scientific work or reporting, please cite:

> Finnish Environment Institute (SYKE).  
> *SDG 6.6.1 Groundwater Analysis – Finland*.  
> GitHub repository.

GRACE data users must also cite the original JPL GRACE/GRACE-FO products.

## Acknowledgements

This work was funded by the European Union through Eurostat SMP Action Grants (SMP-ESS-2023-GEOS-IBA-REGIO, Project Number 101155917).

<img src="assets/EN_Co-fundedbytheEU_RGB_NEG.png" alt="Co-funded by the European Union" width="300">

Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or Eurostat. Neither the European Union nor the granting authority can be held responsible for them.

## License

This project is released under the MIT license.
See the LICENSE file for details.

## Contact

Finnish Environment Institute (SYKE)
