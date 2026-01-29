# SDG 6.6.1 Groundwater Analysis - Finland

Analysis tools for Finland's groundwater assessment under UN Sustainable Development Goal 6.6.1, combining WSFS-O hydrological model simulations with GRACE satellite validation.

## Overview

| Module | Description | Output |
|--------|-------------|--------|
| `a04_wsfs_simulations` | WSFS-O model groundwater trend analysis | Interactive HTML dashboard |
| `a05_grace_vs_wsfs` | GRACE satellite vs WSFS model validation | Validation dashboard + statistics |

## Quick Start

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/sdg661-groundwater-finland.git
cd sdg661-groundwater-finland

# Install dependencies
pip install -r requirements.txt
```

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

The `results/` directory includes pre-generated HTML dashboards for preview:

- `results/a04_wsfs_simulations/finland_wsfs_total_gw_storage_dashboard_2.html`
- `results/a05_grace_vs_wsfs/grace_vs_wsfs_dashboard.html`

Open these directly in a browser to explore the interactive visualizations without running the code.

Running the scripts will regenerate all outputs (dashboards, CSVs, JSONs, logs).

## License

© 2025 Meseret Menberu, Finnish Environment Institute (SYKE).

For research and educational use. Contact author for other uses.

## Contact

Finnish Environment Institute (SYKE)
