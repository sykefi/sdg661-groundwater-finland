from __future__ import annotations

import logging, shutil, json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import pymannkendall as mk

from shared.config import load_config, get_input, get_output

# --------------------------- Config ---------------------------

# Baseline period for anomaly calculation
BASELINE_PERIOD = (2004, 2009)

# Key validation metrics to highlight
VALIDATION_METRICS = [
    "correlation", "rmse", "bias", "trend_agreement", 
    "seasonal_performance", "data_coverage"
]

# Season definitions
SEASONS = {
    "Winter": [12, 1, 2],
    "Spring": [3, 4, 5], 
    "Summer": [6, 7, 8],
    "Autumn": [9, 10, 11]
}

# --------------------------- Logging ---------------------------

def setup_logging(log_file: Path, level: str = "INFO") -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_file),
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler()
    console.setLevel(getattr(logging, level.upper(), logging.INFO))
    console.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
    logging.getLogger().addHandler(console)

# --------------------------- Data Processing ---------------------------

def load_grace_data(grace_file: Path) -> pd.DataFrame:
    """Load and process GRACE TWS anomaly data"""
    try:
        grace_data = pd.read_csv(grace_file, parse_dates=["date"])
        grace_data.set_index("date", inplace=True)
        
        # Normalize to month-end for consistency
        new_index = grace_data.index.to_period("M").to_timestamp("M")
        grace_data.index = new_index
        
        logging.info(f"Loaded GRACE data: {len(grace_data)} records from {grace_data.index.min()} to {grace_data.index.max()}")
        return grace_data
        
    except Exception as e:
        logging.error(f"Error loading GRACE data: {e}")
        raise

def calculate_model_anomalies(model_file: Path, value_column: str, 
                            baseline_period: Tuple[int, int] = BASELINE_PERIOD) -> pd.DataFrame:
    """Calculate model anomalies relative to baseline period"""
    try:
        # Load model data
        model_data = pd.read_csv(model_file, parse_dates=["date"])
        model_data.set_index("date", inplace=True)
        
        # Convert to monthly data (month-end to match GRACE)
        monthly_data = model_data.resample("M").mean()
        
        # Calculate baseline climatology
        baseline_start = f"{baseline_period[0]}-01-01"
        baseline_end = f"{baseline_period[1]}-12-31"
        baseline_data = monthly_data.loc[baseline_start:baseline_end].copy()
        baseline_data["month"] = baseline_data.index.month
        
        # Monthly climatology
        monthly_climatology = baseline_data.groupby("month")[value_column].mean()
        
        # Calculate anomalies
        monthly_data["month"] = monthly_data.index.month
        monthly_data = monthly_data.merge(
            monthly_climatology.rename("climatology"), 
            left_on="month", right_index=True
        )
        monthly_data["anomaly"] = monthly_data[value_column] - monthly_data["climatology"]
        
        logging.info(f"Calculated model anomalies: {len(monthly_data)} records")
        return monthly_data[[value_column, "climatology", "anomaly"]]
        
    except Exception as e:
        logging.error(f"Error calculating model anomalies: {e}")
        raise

def perform_validation_analysis(grace_data: pd.DataFrame, model_data: pd.DataFrame,
                               grace_col: str = "water_thickness", 
                               model_col: str = "anomaly") -> Dict:
    """Comprehensive validation analysis between GRACE and model data"""
    
    # Merge datasets on common timestamps
    merged = pd.merge(
        model_data[model_col].rename("model_tws"),
        grace_data[grace_col].rename("grace_tws"), 
        left_index=True, right_index=True
    )
    
    if len(merged) == 0:
        logging.warning("No overlapping timestamps between GRACE and model data")
        return {}
    
    logging.info(f"Validation analysis on {len(merged)} overlapping timestamps")
    
    results = {}
    
    # 1. Overall correlation and statistics
    correlation = merged["model_tws"].corr(merged["grace_tws"])
    rmse = np.sqrt(((merged["model_tws"] - merged["grace_tws"]) ** 2).mean())
    bias = (merged["model_tws"] - merged["grace_tws"]).mean()
    
    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(
        merged["grace_tws"], merged["model_tws"]
    )
    
    results["overall"] = {
        "correlation": correlation,
        "r_squared": r_value**2,
        "rmse": rmse,
        "bias": bias,
        "regression": {
            "slope": slope,
            "intercept": intercept,
            "p_value": p_value,
            "std_err": std_err
        },
        "n_points": len(merged)
    }
    
    # 2. Seasonal analysis
    merged["month"] = merged.index.month
    seasonal_results = {}
    
    for season, months in SEASONS.items():
        season_data = merged[merged["month"].isin(months)]
        if len(season_data) > 10:  # Minimum 10 points for reliable statistics
            season_corr = season_data["model_tws"].corr(season_data["grace_tws"])
            season_rmse = np.sqrt(((season_data["model_tws"] - season_data["grace_tws"]) ** 2).mean())
            season_bias = (season_data["model_tws"] - season_data["grace_tws"]).mean()
            
            seasonal_results[season] = {
                "correlation": season_corr,
                "rmse": season_rmse,
                "bias": season_bias,
                "n_points": len(season_data)
            }
    
    results["seasonal"] = seasonal_results
    
    # 3. Trend analysis using Mann-Kendall
    # Calculate annual means for trend analysis
    merged["year"] = merged.index.year
    annual_means = merged.groupby("year").agg({
        "model_tws": "mean",
        "grace_tws": "mean"
    }).reset_index()
    
    if len(annual_means) >= 10:  # Need sufficient years for trend analysis
        model_mk = mk.hamed_rao_modification_test(annual_means["model_tws"])
        grace_mk = mk.hamed_rao_modification_test(annual_means["grace_tws"])
        
        results["trends"] = {
            "model": {
                "slope": model_mk.slope,
                "p_value": model_mk.p,
                "trend": model_mk.trend,
                "significant": model_mk.h
            },
            "grace": {
                "slope": grace_mk.slope,
                "p_value": grace_mk.p,
                "trend": grace_mk.trend,
                "significant": grace_mk.h
            },
            "annual_data": annual_means
        }
    
    # 4. Rolling correlation analysis
    if len(merged) >= 24:  # Need at least 2 years for 12-month window
        merged["rolling_corr"] = (
            merged["model_tws"].rolling(window=12, min_periods=6)
            .corr(merged["grace_tws"])
        )
        results["rolling_correlation"] = merged[["model_tws", "grace_tws", "rolling_corr"]]
    
    return results

def generate_grace_wsfs_dashboard(grace_data: pd.DataFrame, model_data: pd.DataFrame,
                                validation_results: Dict, out_html: Path):
    """Generate the professional GRACE vs WSFS comparison dashboard"""
    
    # Prepare data for JavaScript
    dashboard_data = prepare_dashboard_data(grace_data, model_data, validation_results)
    
    # Generate the HTML dashboard
    dashboard_html = create_dashboard_html(dashboard_data)
    
    # Save the dashboard
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(dashboard_html)
    
    logging.info("Generated GRACE vs WSFS dashboard: %s", out_html)

def prepare_dashboard_data(grace_data: pd.DataFrame, model_data: pd.DataFrame,
                         validation_results: Dict) -> Dict:
    """Prepare data for the interactive dashboard"""
    
    dashboard_data = {}
    
    # Time series data for charts
    merged_data = validation_results.get("rolling_correlation", pd.DataFrame())
    if not merged_data.empty:
        time_series = []
        for idx, row in merged_data.iterrows():
            time_series.append({
                "date": int(idx.timestamp() * 1000),  # JavaScript timestamp
                "grace": float(row["grace_tws"]) if pd.notna(row["grace_tws"]) else None,
                "model": float(row["model_tws"]) if pd.notna(row["model_tws"]) else None,
                "correlation": float(row["rolling_corr"]) if pd.notna(row["rolling_corr"]) else None
            })
        dashboard_data["time_series"] = time_series
    
    # Validation metrics
    overall_metrics = validation_results.get("overall", {})
    dashboard_data["metrics"] = {
        "correlation": round(overall_metrics.get("correlation", 0), 3),
        "r_squared": round(overall_metrics.get("r_squared", 0), 3),
        "rmse": round(overall_metrics.get("rmse", 0), 2),
        "bias": round(overall_metrics.get("bias", 0), 2),
        "n_points": overall_metrics.get("n_points", 0)
    }
    
    # Seasonal performance
    seasonal_data = validation_results.get("seasonal", {})
    dashboard_data["seasonal"] = {}
    for season, metrics in seasonal_data.items():
        dashboard_data["seasonal"][season] = {
            "correlation": round(metrics.get("correlation", 0), 3),
            "rmse": round(metrics.get("rmse", 0), 2),
            "bias": round(metrics.get("bias", 0), 2),
            "n_points": metrics.get("n_points", 0)
        }
    
    # Trend analysis
    trends = validation_results.get("trends", {})
    if trends:
        annual_data = trends.get("annual_data", pd.DataFrame())
        # Handle both DataFrame and list formats
        if isinstance(annual_data, list):
            annual_data = pd.DataFrame(annual_data)
        
        if not annual_data.empty:
            trend_data = []
            for _, row in annual_data.iterrows():
                trend_data.append({
                    "year": int(row["year"]),
                    "grace": float(row["grace_tws"]),
                    "model": float(row["model_tws"])
                })
            dashboard_data["trend_data"] = trend_data
        
        dashboard_data["trend_stats"] = {
            "model": {
                "slope": round(trends["model"].get("slope", 0), 3),
                "trend": trends["model"].get("trend", "no trend"),
                "significant": trends["model"].get("significant", False)
            },
            "grace": {
                "slope": round(trends["grace"].get("slope", 0), 3),  
                "trend": trends["grace"].get("trend", "no trend"),
                "significant": trends["grace"].get("significant", False)
            }
        }
    
    # Scatter plot data for correlation analysis
    if not merged_data.empty:
        scatter_data = []
        for idx, row in merged_data.dropna().iterrows():
            scatter_data.append({
                "grace": float(row["grace_tws"]),
                "model": float(row["model_tws"]),
                "year": idx.year,
                "month": idx.month
            })
        dashboard_data["scatter_data"] = scatter_data
    
    return dashboard_data

def create_dashboard_html(dashboard_data: Dict) -> str:
    """Create the complete HTML dashboard with tab-based research workflow"""
    
    # Convert data to JSON for embedding
    def convert_numpy_types(obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    def json_serialize(data):
        if isinstance(data, dict):
            return {k: json_serialize(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [json_serialize(item) for item in data]
        else:
            return convert_numpy_types(data)

    dashboard_data_json = json.dumps(json_serialize(dashboard_data), indent=2)
    
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GRACE vs WSFS Model Validation Dashboard</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns@3"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2.0.1/dist/chartjs-plugin-zoom.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
            overflow-x: hidden;
            min-height: 100vh;
        }}

        .header {{
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            padding: 20px 40px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.15);
        }}

        .header-content {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            max-width: 1600px;
            margin: 0 auto;
        }}

        .logo-section {{
            display: flex;
            align-items: center;
            gap: 15px;
        }}

        .logo {{
            width: 40px;
            height: 40px;
            background: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
            color: #2a5298;
        }}

        .title-section h1 {{
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 5px;
        }}

        .title-section p {{
            font-size: 14px;
            opacity: 0.9;
        }}

        .stats-bar {{
            display: flex;
            gap: 30px;
        }}

        .stat-item {{
            text-align: center;
        }}

        .stat-value {{
            font-size: 28px;
            font-weight: 700;
            display: block;
        }}

        .stat-label {{
            font-size: 12px;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}

        /* Main Container with Tab Layout */
        .main-container {{
            max-width: 1600px;
            margin: 0 auto;
            padding: 30px 40px;
        }}

        /* Research Workflow Tabs */
        .research-tabs {{
            display: flex;
            gap: 8px;
            margin-bottom: 30px;
            background: rgba(255,255,255,0.1);
            padding: 8px;
            border-radius: 12px;
            backdrop-filter: blur(10px);
        }}

        .research-tab {{
            padding: 15px 25px;
            border: none;
            background: transparent;
            color: white;
            border-radius: 8px;
            cursor: pointer;
            font-size: 15px;
            font-weight: 500;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 8px;
            opacity: 0.7;
        }}

        .research-tab.active {{
            background: white;
            color: #2a5298;
            opacity: 1;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }}

        .research-tab:hover:not(.active) {{
            opacity: 1;
            background: rgba(255,255,255,0.1);
        }}

        /* Tab Content Areas */
        .tab-content {{
            display: none;
            grid-template-columns: 1fr 350px;
            gap: 30px;
            min-height: 70vh;
        }}

        .tab-content.active {{
            display: grid;
        }}

        /* Charts Panel */
        .charts-panel {{
            display: flex;
            flex-direction: column;
            gap: 20px;
        }}

        .chart-container {{
            background: white;
            border-radius: 16px;
            padding: 25px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.12);
            border: 1px solid rgba(255,255,255,0.18);
            flex: 1;
            min-height: 400px;
        }}

        .chart-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }}

        .chart-title {{
            font-size: 18px;
            font-weight: 600;
            color: #333;
        }}

        .chart-canvas {{
            height: 350px !important;
        }}

        /* Insights Panel */
        .insights-panel {{
            display: flex;
            flex-direction: column;
            gap: 20px;
        }}

        .insight-card {{
            background: white;
            padding: 25px;
            border-radius: 16px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.12);
            border: 1px solid rgba(255,255,255,0.18);
        }}

        .card-header {{
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 20px;
        }}

        .card-icon {{
            width: 32px;
            height: 32px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            color: white;
        }}

        .icon-correlation {{ background: linear-gradient(135deg, #3b82f6, #1e40af); }}
        .icon-seasonal {{ background: linear-gradient(135deg, #10b981, #047857); }}
        .icon-trends {{ background: linear-gradient(135deg, #f59e0b, #d97706); }}
        .icon-quality {{ background: linear-gradient(135deg, #8b5cf6, #7c3aed); }}

        .card-title {{
            font-size: 16px;
            font-weight: 600;
            color: #333;
        }}

        /* Metrics Display */
        .metrics-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }}

        .metric-item {{
            text-align: center;
            padding: 15px;
            background: linear-gradient(135deg, #f8fafc, #e2e8f0);
            border-radius: 8px;
            border: 1px solid #e2e8f0;
        }}

        .metric-value {{
            font-size: 24px;
            font-weight: 700;
            color: #1e293b;
            display: block;
        }}

        .metric-label {{
            font-size: 12px;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 4px;
        }}

        /* Seasonal Performance */
        .seasonal-grid {{
            display: grid;
            gap: 12px;
        }}

        .seasonal-item {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            background: linear-gradient(135deg, #f8fafc, #e2e8f0);
            border-radius: 8px;
            border: 1px solid #e2e8f0;
        }}

        .seasonal-name {{
            font-weight: 500;
            color: #374151;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .seasonal-correlation {{
            font-weight: 600;
            color: #1e293b;
            padding: 4px 8px;
            background: white;
            border-radius: 4px;
            border: 1px solid #d1d5db;
        }}

        /* Trend Analysis */
        .trend-comparison {{
            display: grid;
            gap: 15px;
        }}

        .trend-item {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 15px;
            background: linear-gradient(135deg, #f8fafc, #e2e8f0);
            border-radius: 8px;
            border: 1px solid #e2e8f0;
        }}

        .trend-label {{
            font-weight: 500;
            color: #374151;
        }}

        .trend-value {{
            font-weight: 600;
            color: #1e293b;
            padding: 4px 8px;
            background: white;
            border-radius: 4px;
            border: 1px solid #d1d5db;
        }}

        .trend-significant {{
            color: #059669;
        }}

        .trend-not-significant {{
            color: #6b7280;
        }}

        /* Quality Metrics */
        .quality-metrics {{
            display: grid;
            gap: 12px;
        }}

        .quality-item {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid #f1f5f9;
        }}

        .quality-item:last-child {{
            border-bottom: none;
        }}

        .quality-label {{
            font-size: 13px;
            color: #64748b;
        }}

        .quality-value {{
            font-size: 13px;
            font-weight: 600;
            color: #1e293b;
        }}

        /* Research Workflow Highlights */
        .workflow-highlight {{
            background: linear-gradient(135deg, #eff6ff, #dbeafe);
            border: 1px solid #bfdbfe;
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 20px;
        }}

        .workflow-highlight h4 {{
            color: #1e40af;
            font-size: 14px;
            font-weight: 600;
            margin-bottom: 8px;
        }}

        .workflow-highlight p {{
            color: #1e40af;
            font-size: 13px;
            line-height: 1.4;
        }}

        /* Responsive Design */
        @media (max-width: 1400px) {{
            .tab-content {{
                grid-template-columns: 1fr;
            }}
            
            .insights-panel {{
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                grid-template-rows: auto;
            }}
        }}

        @media (max-width: 768px) {{
            .header {{
                padding: 15px 20px;
            }}
            
            .header-content {{
                flex-direction: column;
                gap: 15px;
            }}
            
            .stats-bar {{
                gap: 20px;
            }}
            
            .research-tabs {{
                flex-wrap: wrap;
            }}
            
            .main-container {{
                padding: 20px;
            }}
        }}
    </style>
</head>
<body>
    <header class="header">
        <div class="header-content">
            <div class="logo-section">
                <div class="logo">🛰️</div>
                <div class="title-section">
                    <h1>GRACE vs WSFS Model Validation</h1>
                    <p>Satellite-based validation of the WSFS hydrological model total water storage</p>
                </div>
            </div>
            <div class="stats-bar">
                <div class="stat-item">
                    <span class="stat-value" id="correlation-stat">0.000</span>
                    <span class="stat-label">CORRELATION</span>
                </div>
                <div class="stat-item">
                    <span class="stat-value" id="data-points">0</span>
                    <span class="stat-label">DATA POINTS</span>
                </div>
                <div class="stat-item">
                    <span class="stat-value">Live</span>
                    <span class="stat-label">STATUS</span>
                </div>
            </div>
        </div>
    </header>

    <div class="main-container">
        <!-- Research Workflow Tabs -->
        <div class="research-tabs">
            <button class="research-tab active" data-tab="monthly">
                📊 Monthly Data
            </button>
            <button class="research-tab" data-tab="seasonal">
                🗓️ Seasonal Performance  
            </button>
            <button class="research-tab" data-tab="annual">
                📈 Annual Trends
            </button>
        </div>

        <!-- Monthly Data Tab -->
        <div id="monthly-tab" class="tab-content active">
            <div class="charts-panel">
                <div class="workflow-highlight">
                    <h4>Research Focus: Overall Correlation Analysis</h4>
                    <p>Start here to assess the fundamental relationship between GRACE satellite observations and the Semi-Distributed Conceptual Hydrological Model: WSFS. This view shows monthly-scale validation metrics and time series patterns.</p>
                </div>
                
                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Monthly Time Series Comparison</h3>
                        <button id="resetTimeSeriesZoom" style="padding: 6px 12px; font-size: 12px; background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 4px; cursor: pointer;">Reset Zoom</button>
                    </div>
                    <canvas id="monthlyChart" class="chart-canvas"></canvas>
                </div>
                
                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Correlation Scatter Plot</h3>
                        <div style="font-size: 12px; color: #6c757d;">Colors represent years: Purple (2002) → Yellow (2024)</div>
                        <button id="resetScatterZoom" style="padding: 6px 12px; font-size: 12px; background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 4px; cursor: pointer;">Reset Zoom</button>
                    </div>
                    <canvas id="monthlyScatterChart" class="chart-canvas"></canvas>
                </div>

                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Residual Analysis (GRACE - Model)</h3>
                        <button id="resetResidualZoom" style="padding: 6px 12px; font-size: 12px; background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 4px; cursor: pointer;">Reset Zoom</button>
                    </div>
                    <canvas id="residualChart" class="chart-canvas"></canvas>
                </div>
            </div>

            <div class="insights-panel">
                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-correlation">📊</div>
                        <h3 class="card-title">Validation Metrics</h3>
                    </div>
                    <div class="metrics-grid">
                        <div class="metric-item">
                            <span class="metric-value" id="correlation-value">0.000</span>
                            <span class="metric-label">Correlation (r)</span>
                        </div>
                        <div class="metric-item">
                            <span class="metric-value" id="r-squared-value">0.000</span>
                            <span class="metric-label">R²</span>
                        </div>
                        <div class="metric-item">
                            <span class="metric-value" id="rmse-value">0.00</span>
                            <span class="metric-label">RMSE (cm)</span>
                        </div>
                        <div class="metric-item">
                            <span class="metric-value" id="bias-value">0.00</span>
                            <span class="metric-label">Bias (cm)</span>
                        </div>
                    </div>
                </div>

                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-quality">🔍</div>
                        <h3 class="card-title">Data Quality & Coverage</h3>
                    </div>
                    <div class="quality-metrics">
                        <div class="quality-item">
                            <span class="quality-label">Analysis Method</span>
                            <span class="quality-value">Mann-Kendall</span>
                        </div>
                        <div class="quality-item">
                            <span class="quality-label">Baseline Period</span>
                            <span class="quality-value">2004-2009</span>
                        </div>
                        <div class="quality-item">
                            <span class="quality-label">Data Source</span>
                            <span class="quality-value">GRACE Mascon RL06</span>
                        </div>
                        <div class="quality-item">
                            <span class="quality-label">Total Data Points</span>
                            <span class="quality-value" id="monthly-data-points">0</span>
                        </div>
                        <div style="margin-top: 15px; padding: 12px; background: #f8fafc; border-radius: 6px; border-left: 3px solid #3b82f6;">
                            <h5 style="margin: 0 0 8px 0; font-size: 13px; font-weight: 600; color: #1e40af;">Methodology Note</h5>
                            <p style="margin: 0; font-size: 12px; color: #4b5563; line-height: 1.4;">
                                <strong>Baseline Period:</strong> 2004-2009 monthly climatology<br>
                                <strong>Calculation:</strong> Monthly values minus corresponding month's 6-year average<br>
                                <strong>Spatial Coverage:</strong> Finland-wide averages from gridded datasets<br>
                                <strong>GRACE Data:</strong> NASA/GRACE/MASS_GRIDS_V04/MASCON (RL06.3Mv04)<br>
                                <strong>GRACE Processing:</strong> JPL Mascon approach with geophysical constraints<br>
                                <strong>Model Data:</strong> WSFS (Watershed Simulation and Forecasting System)<br>
                                <strong>Model Source:</strong> Finnish Environment Institute (Syke) operational system<br>
                                <strong>Data Access:</strong> GRACE data downloadable via Google Earth Engine<br>
                                <strong>Reference:</strong> See project documentation for extraction code<br>
                                <strong>Units:</strong> Equivalent water thickness (cm) for direct comparison
                            </p>
                            <details style="margin-top: 8px;">
                                <summary style="font-size: 11px; color: #6b7280; cursor: pointer;">Dataset Details</summary>
                                <p style="margin: 4px 0 0 0; font-size: 11px; color: #6b7280; line-height: 1.3;">
                                    GRACE Mascon RL06.3Mv04 provides gridded monthly global water storage anomalies processed by JPL using 4,551 independent mass concentration functions on a 3-degree equal-area grid. Data includes intrinsic error removal - no additional filtering required.
                                </p>
                            </details>
                            <details style="margin-top: 8px;">
                                <summary style="font-size: 11px; color: #6b7280; cursor: pointer;">Model Details</summary>
                                <p style="margin: 4px 0 0 0; font-size: 11px; color: #6b7280; line-height: 1.3;">
                                    WSFS (Watershed Simulation and Forecasting System) covers the whole of Finland and is used operationally by the Finnish Environment Institute (Syke) for forecasting water levels and discharges, flood warnings, and calculating nutrient loads to the Baltic Sea.
                                </p>
                            </details>
                        </div>                     
                    </div>
                </div>
            </div>
        </div>

        <!-- Seasonal Performance Tab -->
        <div id="seasonal-tab" class="tab-content">
            <div class="charts-panel">
                <div class="workflow-highlight">
                    <h4>Research Focus: Seasonal Pattern Deep-Dive</h4>
                    <p>Examine how your model performs across different seasons. Critical for understanding hydrological cycle representation and identifying seasonal biases in your model.</p>
                </div>

                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Seasonal Performance Comparison</h3>
                    </div>
                    <canvas id="seasonalChart" class="chart-canvas"></canvas>
                </div>

                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Monthly Climatology Analysis</h3>
                    </div>
                    <canvas id="climatologyChart" class="chart-canvas"></canvas>
                </div>
            </div>

            <div class="insights-panel">
                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-seasonal">🗓️</div>
                        <h3 class="card-title">Seasonal Correlations</h3>
                    </div>
                    <div class="seasonal-grid" id="seasonal-performance">
                        <!-- Seasonal data will be populated by JavaScript -->
                    </div>
                </div>

                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-correlation">📊</div>
                        <h3 class="card-title">Seasonal Statistics</h3>
                    </div>
                    <div id="seasonal-stats">
                        <!-- Seasonal statistics will be populated -->
                    </div>
                </div>
                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-climatology">📈</div>
                        <h3 class="card-title">Climatology Insights</h3>
                    </div>
                    <div class="climatology-insights">
                        <p class="quality-label">Monthly climatology reveals distinct seasonal patterns with GRACE showing strong winter-spring peaks (~5 cm) and pronounced summer-fall lows (~-3 cm).<br>
                        The model captures the general seasonal cycle but significantly underestimates the amplitude - overestimating summer water storage and underestimating winter accumulation, 
                        with winter showing the highest RMSE (6.52 cm).</p>
                    </div>
                </div>
            </div>
        </div>

        <!-- Annual Trends Tab -->
        <div id="annual-tab" class="tab-content">
            <div class="charts-panel">
                <div class="workflow-highlight">
                    <h4>Research Focus: Long-term Trend Assessment</h4>
                    <p>Evaluate long-term trends and inter-annual variability. Essential for understanding climate change signals and validating the WSFS hydrological model's ability to capture long-term water storage changes.</p>
                </div>

                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Annual Trend Analysis</h3>
                    </div>
                    <canvas id="trendsChart" class="chart-canvas"></canvas>
                </div>

                <div class="chart-container">
                    <div class="chart-header">
                        <h3 class="chart-title">Rolling Correlation Analysis</h3>
                    </div>
                    <canvas id="rollingChart" class="chart-canvas"></canvas>
                </div>
            </div>

            <div class="insights-panel">
                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-trends">📈</div>
                        <h3 class="card-title">Trend Comparison</h3>
                    </div>
                    <div class="trend-comparison" id="trend-comparison">
                        <!-- Trend data will be populated by JavaScript -->
                    </div>
                </div>

                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-quality">🔍</div>
                        <h3 class="card-title">Trend Statistics</h3>
                    </div>
                    <div id="trend-stats">
                        <!-- Trend statistics will be populated -->
                    </div>
                </div>

                <div class="insight-card">
                    <div class="card-header">
                        <div class="card-icon icon-correlation">📊</div>
                        <h3 class="card-title">Correlation Insights</h3>
                    </div>
                    <div class="correlation-insights">
                        <p class="quality-label">Rolling correlation shows significant temporal variability (-0.7 to +0.8). 
                        However, despite good recent correlations, the model significantly underestimates GRACE's long-term trend magnitude (0.120 vs 0.371 cm/year).</p>
                    </div>
                </div>

            </div>
        </div>
    </div>

    <script>
        const DASHBOARD_DATA = {dashboard_data_json};
        
        class ValidationDashboard {{
            constructor() {{
                this.currentTab = 'monthly';
                this.charts = {{}};
                this.data = DASHBOARD_DATA;
                
                this.init();
            }}

            init() {{
                this.updateHeaderStats();
                this.updateValidationMetrics();
                this.updateSeasonalPerformance();
                this.updateTrendAnalysis();
                this.initCharts();
                this.bindEvents();
            }}

            updateHeaderStats() {{
                const metrics = this.data.metrics || {{}};
                document.getElementById('correlation-stat').textContent = metrics.correlation?.toFixed(2) || '0.000';
                document.getElementById('data-points').textContent = metrics.n_points || '0';
            }}

            updateValidationMetrics() {{
                const metrics = this.data.metrics || {{}};
                document.getElementById('correlation-value').textContent = metrics.correlation?.toFixed(2) || '0.000';
                document.getElementById('r-squared-value').textContent = metrics.r_squared?.toFixed(2) || '0.000';
                document.getElementById('rmse-value').textContent = metrics.rmse?.toFixed(2) || '0.00';
                document.getElementById('bias-value').textContent = metrics.bias?.toFixed(2) || '0.00';
                document.getElementById('monthly-data-points').textContent = metrics.n_points || '0';
            }}

            updateSeasonalPerformance() {{
                const seasonal = this.data.seasonal || {{}};
                const container = document.getElementById('seasonal-performance');
                container.innerHTML = '';

                const seasonIcons = {{
                    'Winter': '❄️',
                    'Spring': '🌸', 
                    'Summer': '☀️',
                    'Autumn': '🍂'
                }};

                const seasons = ['Winter', 'Spring', 'Summer', 'Autumn'];
                seasons.forEach(season => {{
                    if (seasonal[season]) {{
                        const item = document.createElement('div');
                        item.className = 'seasonal-item';
                        item.innerHTML = `
                            <span class="seasonal-name">${{seasonIcons[season]}} ${{season}}</span>
                            <span class="seasonal-correlation">${{seasonal[season].correlation?.toFixed(2) || '0.000'}}</span>
                        `;
                        container.appendChild(item);
                    }}
                }});

                // Add seasonal statistics
                const statsContainer = document.getElementById('seasonal-stats');
                if (statsContainer) {{
                    statsContainer.innerHTML = '';
                    seasons.forEach(season => {{
                        if (seasonal[season]) {{
                            const statsItem = document.createElement('div');
                            statsItem.className = 'quality-item';
                            statsItem.innerHTML = `
                                <span class="quality-label">${{season}} RMSE</span>
                                <span class="quality-value">${{seasonal[season].rmse?.toFixed(2) || '0.00'}} cm</span>
                            `;
                            statsContainer.appendChild(statsItem);
                        }}
                    }});
                }}
            }}

            updateTrendAnalysis() {{
                const trends = this.data.trend_stats || {{}};
                const container = document.getElementById('trend-comparison');
                container.innerHTML = '';

                if (trends.grace && trends.model) {{
                    const graceItem = document.createElement('div');
                    graceItem.className = 'trend-item';
                    const graceClass = trends.grace.significant ? 'trend-significant' : 'trend-not-significant';
                    graceItem.innerHTML = `
                        <span class="trend-label">🛰️ GRACE Trend</span>
                        <span class="trend-value ${{graceClass}}">${{trends.grace.slope?.toFixed(3) || '0.000'}} cm/year</span>
                    `;
                    container.appendChild(graceItem);

                    const modelItem = document.createElement('div');
                    modelItem.className = 'trend-item';
                    const modelClass = trends.model.significant ? 'trend-significant' : 'trend-not-significant';
                    modelItem.innerHTML = `
                        <span class="trend-label">🏞️ Model Trend</span>
                        <span class="trend-value ${{modelClass}}">${{trends.model.slope?.toFixed(3) || '0.000'}} cm/year</span>
                    `;
                    container.appendChild(modelItem);
                }}

                // Add trend statistics
                const statsContainer = document.getElementById('trend-stats');
                if (statsContainer && trends.grace && trends.model) {{
                    statsContainer.innerHTML = `
                        <div class="quality-item">
                            <span class="quality-label">GRACE p-value</span>
                            <span class="quality-value">${{trends.grace.p_value?.toFixed(4) || '0.0000'}}</span>
                        </div>
                        <div class="quality-item">
                            <span class="quality-label">Model p-value</span>
                            <span class="quality-value">${{trends.model.p_value?.toFixed(4) || '0.0000'}}</span>
                        </div>
                        <div class="quality-item">
                            <span class="quality-label">Trend Agreement</span>
                            <span class="quality-value">${{this.calculateTrendAgreement(trends)}}</span>
                        </div>
                    `;
                }}
            }}

            calculateTrendAgreement(trends) {{
                if (!trends.grace || !trends.model) return 'N/A';
                const graceTrend = trends.grace.trend;
                const modelTrend = trends.model.trend;
                return graceTrend === modelTrend ? 'Agreement' : 'Disagreement';
            }}

            calculateRegressionLine(data) {{
                if (data.length === 0) return [];
                
                const xValues = data.map(d => d.grace);
                const yValues = data.map(d => d.model);
                
                const xMean = xValues.reduce((a, b) => a + b, 0) / xValues.length;
                const yMean = yValues.reduce((a, b) => a + b, 0) / yValues.length;
                
                let numerator = 0;
                let denominator = 0;
                
                for (let i = 0; i < xValues.length; i++) {{
                    numerator += (xValues[i] - xMean) * (yValues[i] - yMean);
                    denominator += (xValues[i] - xMean) * (xValues[i] - xMean);
                }}
                
                const slope = numerator / denominator;
                const intercept = yMean - slope * xMean;
                
                const minX = Math.min(...xValues);
                const maxX = Math.max(...xValues);
                
                return [
                    {{ x: minX, y: slope * minX + intercept }},
                    {{ x: maxX, y: slope * maxX + intercept }}
                ];
            }}

            calculate11Line(data) {{
                if (data.length === 0) return [];
                
                const xValues = data.map(d => d.grace);
                const minVal = Math.min(...xValues);
                const maxVal = Math.max(...xValues);
                
                return [
                    {{ x: minVal, y: minVal }},
                    {{ x: maxVal, y: maxVal }}
                ];
            }}

            calculateTimeTrend(timeSeries, variable) {{
                const validData = timeSeries.filter(d => d[variable] !== null);
                if (validData.length < 2) return [];
                
                const xValues = validData.map(d => new Date(d.date).getTime());
                const yValues = validData.map(d => d[variable]);
                
                const xMean = xValues.reduce((a, b) => a + b, 0) / xValues.length;
                const yMean = yValues.reduce((a, b) => a + b, 0) / yValues.length;
                
                let numerator = 0;
                let denominator = 0;
                
                for (let i = 0; i < xValues.length; i++) {{
                    numerator += (xValues[i] - xMean) * (yValues[i] - yMean);
                    denominator += (xValues[i] - xMean) * (xValues[i] - xMean);
                }}
                
                const slope = numerator / denominator;
                const intercept = yMean - slope * xMean;
                
                const startTime = Math.min(...xValues);
                const endTime = Math.max(...xValues);
                
                return [
                    {{ x: new Date(startTime), y: slope * startTime + intercept }},
                    {{ x: new Date(endTime), y: slope * endTime + intercept }}
                ];
            }}

            calculateAnnualTrendLine(variable) {{
                const trendData = this.data.trend_data || [];
                const trends = this.data.trend_stats || {{}};
                
                if (!trends[variable] || trendData.length < 2) return [];
                
                const slope = trends[variable].slope;
                const years = trendData.map(d => d.year);
                const values = trendData.map(d => d[variable]);
                const meanYear = years.reduce((a, b) => a + b, 0) / years.length;
                const meanValue = values.reduce((a, b) => a + b, 0) / values.length;
                
                const startYear = Math.min(...years);
                const endYear = Math.max(...years);
                
                // Calculate trend line points
                const startValue = meanValue + slope * (startYear - meanYear);
                const endValue = meanValue + slope * (endYear - meanYear);
                
                return [
                    {{ x: new Date(startYear, 0, 1), y: startValue }},
                    {{ x: new Date(endYear, 0, 1), y: endValue }}
                ];
            }}

            getYearColor(year, alpha = 0.6) {{
                const minYear = 2002;
                const maxYear = 2024;
                const normalized = (year - minYear) / (maxYear - minYear);
                
                // Create color gradient from purple (early) to yellow (recent)
                const hue = 270 - (normalized * 180); // 270 (purple) to 90 (yellow)
                const saturation = 70;
                const lightness = 50;
                
                return `hsla(${{hue}}, ${{saturation}}%, ${{lightness}}%, ${{alpha}})`;
            }}

            initCharts() {{
                // Monthly Tab Charts
                this.initMonthlyTimeSeriesChart();
                this.initMonthlyScatterChart();
                this.initResidualChart();
                
                // Seasonal Tab Charts  
                this.initSeasonalChart();
                this.initClimatologyChart();
                
                // Annual Tab Charts
                this.initTrendsChart();
                this.initRollingChart();
            }}

            initMonthlyTimeSeriesChart() {{
                const ctx = document.getElementById('monthlyChart').getContext('2d');
                const timeSeries = this.data.time_series || [];
                
                this.charts.monthly = new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        datasets: [
                            {{
                                label: 'GRACE TWS Anomaly',
                                data: timeSeries.map(d => ({{ x: new Date(d.date), y: d.grace }})).filter(d => d.y !== null),
                                borderColor: '#dc3545',
                                backgroundColor: 'rgba(220, 53, 69, 0.1)',
                                borderWidth: 2,
                                pointRadius: 0,
                                pointHoverRadius: 4,
                                fill: false
                            }},
                            {{
                                label: 'WSFS Model TWS Anomaly',
                                data: timeSeries.map(d => ({{ x: new Date(d.date), y: d.model }})).filter(d => d.y !== null),
                                borderColor: '#28a745',
                                backgroundColor: 'rgba(40, 167, 69, 0.1)',
                                borderWidth: 2,
                                pointRadius: 0,
                                pointHoverRadius: 4,
                                fill: false
                            }},
                            {{
                                label: 'GRACE Trend',
                                data: this.calculateTimeTrend(timeSeries, 'grace'),
                                type: 'line',
                                borderColor: 'rgba(220, 53, 69, 0.5)',
                                borderWidth: 2,
                                borderDash: [10, 5],
                                pointRadius: 0,
                                fill: false
                            }},
                            {{
                                label: 'Model Trend',
                                data: this.calculateTimeTrend(timeSeries, 'model'),
                                type: 'line',
                                borderColor: 'rgba(40, 167, 69, 0.5)',
                                borderWidth: 2,
                                borderDash: [10, 5],
                                pointRadius: 0,
                                fill: false
                            }},
                            {{
                                label: 'Zero Baseline',
                                data: [
                                    {{ x: new Date(Math.min(...timeSeries.map(d => d.date))), y: 0 }},
                                    {{ x: new Date(Math.max(...timeSeries.map(d => d.date))), y: 0 }}
                                ],
                                type: 'line',
                                borderColor: '#6c757d',
                                borderWidth: 1,
                                borderDash: [3, 3],
                                pointRadius: 0,
                                fill: false,
                                order: 5
                            }},
                            {{
                                label: 'Baseline Period (2004-2009)',
                                data: [
                                    {{ x: new Date('2004-01-01'), y: Math.min(...timeSeries.map(d => Math.min(d.grace || 0, d.model || 0))) }},
                                    {{ x: new Date('2009-12-31'), y: Math.min(...timeSeries.map(d => Math.min(d.grace || 0, d.model || 0))) }}
                                ],
                                backgroundColor: 'rgba(255, 193, 7, 0.15)',
                                borderColor: 'transparent',
                                pointRadius: 0,
                                fill: '+1',
                                order: 10
                            }},
                            {{
                                label: '',
                                data: [
                                    {{ x: new Date('2004-01-01'), y: Math.max(...timeSeries.map(d => Math.max(d.grace || 0, d.model || 0))) }},
                                    {{ x: new Date('2009-12-31'), y: Math.max(...timeSeries.map(d => Math.max(d.grace || 0, d.model || 0))) }}
                                ],
                                backgroundColor: 'transparent',
                                borderColor: 'transparent',
                                pointRadius: 0,
                                fill: false,
                                order: 10
                            }},
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                            intersect: false,
                            mode: 'index'
                        }},
                        plugins: {{
                            legend: {{
                                display: true,
                                position: 'top',
                                labels: {{
                                    filter: function(legendItem) {{
                                        return legendItem.text !== 'Zero Baseline';
                                    }}
                                }}
                            }},
                            zoom: {{
                                pan: {{
                                    enabled: true,
                                    mode: 'x'
                                }},
                                zoom: {{
                                    wheel: {{
                                        enabled: true
                                    }},
                                    pinch: {{
                                        enabled: true
                                    }},
                                    mode: 'x'
                                }}
                            }}
                        }},
                        scales: {{
                            x: {{
                                type: 'time',
                                time: {{
                                    unit: 'year',
                                    displayFormats: {{
                                        year: 'yyyy',
                                        month: 'MMM yyyy'
                                    }},
                                    tooltipFormat: 'MMM yyyy'
                                }},
                                title: {{
                                    display: true,
                                    text: 'Year'
                                }}
                            }},
                            y: {{
                                title: {{
                                    display: true,
                                    text: 'Total Water Storage Anomaly (cm)'
                                }}
                            }}
                        }}
                    }}
                }});
            }}

            initMonthlyScatterChart() {{
                const ctx = document.getElementById('monthlyScatterChart').getContext('2d');
                const scatterData = this.data.scatter_data || [];
                
                this.charts.monthlyScatter = new Chart(ctx, {{
                    type: 'scatter',
                    data: {{
                        datasets: [
                            {{
                                label: 'Model vs GRACE',
                                data: scatterData.map(d => ({{ x: d.grace, y: d.model }})),
                                backgroundColor: scatterData.map(d => this.getYearColor(d.year)),
                                borderColor: scatterData.map(d => this.getYearColor(d.year, 1.0)),
                                borderWidth: 1,
                                pointRadius: 4,
                                showLine: false
                            }},
                            {{
                                label: 'Regression Line',
                                data: this.calculateRegressionLine(scatterData),
                                type: 'line',
                                borderColor: '#dc3545',
                                borderWidth: 2,
                                pointRadius: 0,
                                showLine: true,
                                fill: false
                            }},
                            {{
                                label: '1:1 Line',
                                data: this.calculate11Line(scatterData),
                                type: 'line',
                                borderColor: '#6c757d',
                                borderWidth: 1,
                                borderDash: [5, 5],
                                pointRadius: 0,
                                showLine: true,
                                fill: false
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                            intersect: false,
                            mode: 'nearest',
                            axis: 'xy'
                        }},
                        onHover: function(event, elements) {{
                            event.native.target.style.cursor = elements.length > 0 ? 'pointer' : 'default';
                        }},
                        plugins: {{
                            legend: {{
                                display: true,
                                position: 'top',
                                labels: {{
                                    filter: function(legendItem) {{
                                        return legendItem.text === 'Regression Line' || legendItem.text === '1:1 Line';
                                    }},
                                }}
                            }},
                            tooltip: {{
                                filter: function(tooltipItem) {{
                                    return tooltipItem.datasetIndex === 0; // Only show tooltip for scatter points, not lines
                                }}
                            }},
                            zoom: {{
                                pan: {{
                                    enabled: true,
                                    mode: 'xy'
                                }},
                                zoom: {{
                                    wheel: {{
                                        enabled: true
                                    }},
                                    pinch: {{
                                        enabled: true
                                    }},
                                    mode: 'xy'
                                }}
                            }}
                        }},
                        scales: {{
                            x: {{
                                title: {{
                                    display: true,
                                    text: 'GRACE TWS Anomaly (cm)'
                                }}
                            }},
                            y: {{
                                title: {{
                                    display: true,
                                    text: 'Model TWS Anomaly (cm)'
                                }}
                            }}
                        }}
                    }}
                }});
            }}

            initResidualChart() {{
                const ctx = document.getElementById('residualChart').getContext('2d');
                const timeSeries = this.data.time_series || [];
                
                // Calculate monthly residuals with seasonal classification
                const residualData = timeSeries.map(d => {{
                    if (d.grace !== null && d.model !== null) {{
                        const date = new Date(d.date);
                        const month = date.getMonth() + 1; // 1-12
                        const residual = d.grace - d.model;
                        
                        let season;
                        if ([12, 1, 2].includes(month)) season = 'Winter';
                        else if ([3, 4, 5].includes(month)) season = 'Spring';
                        else if ([6, 7, 8].includes(month)) season = 'Summer';
                        else season = 'Autumn';
                        
                        return {{
                            x: date,
                            y: residual,
                            season: season,
                            isPositive: residual > 0
                        }};
                    }}
                    return null;
                }}).filter(d => d !== null);

                // Group by season AND sign
                const seasonalData = {{
                    'Winter+': residualData.filter(d => d.season === 'Winter' && d.isPositive),
                    'Winter-': residualData.filter(d => d.season === 'Winter' && !d.isPositive),
                    'Spring+': residualData.filter(d => d.season === 'Spring' && d.isPositive),
                    'Spring-': residualData.filter(d => d.season === 'Spring' && !d.isPositive),
                    'Summer+': residualData.filter(d => d.season === 'Summer' && d.isPositive),
                    'Summer-': residualData.filter(d => d.season === 'Summer' && !d.isPositive),
                    'Autumn+': residualData.filter(d => d.season === 'Autumn' && d.isPositive),
                    'Autumn-': residualData.filter(d => d.season === 'Autumn' && !d.isPositive)
                }};
                
                this.charts.residual = new Chart(ctx, {{
                    type: 'scatter',
                    data: {{
                        datasets: [
                            {{
                                label: 'Winter Underestimate',
                                data: seasonalData['Winter+'],
                                backgroundColor: 'rgba(0, 123, 255, 0.7)',
                                borderColor: '#007bff',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Winter Overestimate', 
                                data: seasonalData['Winter-'],
                                backgroundColor: 'rgba(0, 123, 255, 0.3)',
                                borderColor: '#007bff',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Spring Underestimate',
                                data: seasonalData['Spring+'],
                                backgroundColor: 'rgba(40, 167, 69, 0.7)',
                                borderColor: '#28a745',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Spring Overestimate',
                                data: seasonalData['Spring-'],
                                backgroundColor: 'rgba(40, 167, 69, 0.3)',
                                borderColor: '#28a745',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Summer Underestimate',
                                data: seasonalData['Summer+'],
                                backgroundColor: 'rgba(255, 193, 7, 0.7)',
                                borderColor: '#ffc107',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Summer Overestimate',
                                data: seasonalData['Summer-'],
                                backgroundColor: 'rgba(255, 193, 7, 0.3)',
                                borderColor: '#ffc107',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Autumn Underestimate',
                                data: seasonalData['Autumn+'],
                                backgroundColor: 'rgba(220, 53, 69, 0.7)',
                                borderColor: '#dc3545',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Autumn Overestimate',
                                data: seasonalData['Autumn-'],
                                backgroundColor: 'rgba(220, 53, 69, 0.3)',
                                borderColor: '#dc3545',
                                pointRadius: 3
                            }},
                            {{
                                label: 'Zero Line',
                                data: [
                                    {{ x: new Date(Math.min(...timeSeries.map(d => d.date))), y: 0 }},
                                    {{ x: new Date(Math.max(...timeSeries.map(d => d.date))), y: 0 }}
                                ],
                                type: 'line',
                                borderColor: '#6c757d',
                                borderWidth: 1,
                                borderDash: [3, 3],
                                pointRadius: 0,
                                fill: false,
                                order: 5
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                            intersect: false,
                            mode: 'nearest'
                        }},
                        plugins: {{
                            legend: {{
                                display: true,
                                position: 'top',
                                labels: {{
                                    filter: function(legendItem) {{
                                        return legendItem.text !== 'Zero Line';
                                    }}
                                }},
                            tooltip: {{
                                mode: 'nearest',
                                intersect: false
                            }},
                            }},
                            zoom: {{
                                pan: {{
                                    enabled: true,
                                    mode: 'x'
                                }},
                                zoom: {{
                                    wheel: {{
                                        enabled: true
                                    }},
                                    pinch: {{
                                        enabled: true
                                    }},
                                    mode: 'x'
                                }}
                            }}
                        }},
                        scales: {{
                            x: {{
                                type: 'time',
                                time: {{
                                    unit: 'year',
                                    displayFormats: {{
                                        year: 'yyyy',
                                        month: 'MMM yyyy'
                                    }},
                                    tooltipFormat: 'MMM yyyy'
                                }},
                                title: {{
                                    display: true,
                                    text: 'Year'
                                }}
                            }},
                            y: {{
                                title: {{
                                    display: true,
                                    text: 'Residual (cm)'
                                }}
                            }}
                        }}
                    }}
                }});
            }}

            initSeasonalChart() {{
                const ctx = document.getElementById('seasonalChart').getContext('2d');
                const scatterData = this.data.scatter_data || [];
                
                // Group data by season
                const seasonData = {{
                    'Winter': scatterData.filter(d => [12, 1, 2].includes(d.month)),
                    'Spring': scatterData.filter(d => [3, 4, 5].includes(d.month)),
                    'Summer': scatterData.filter(d => [6, 7, 8].includes(d.month)),
                    'Autumn': scatterData.filter(d => [9, 10, 11].includes(d.month))
                }};
                
                const seasonColors = {{
                    'Winter': '#007bff',
                    'Spring': '#28a745', 
                    'Summer': '#ffc107',
                    'Autumn': '#dc3545'
                }};
                
                this.charts.seasonal = new Chart(ctx, {{
                    type: 'scatter',
                    data: {{
                        datasets: Object.keys(seasonData).map(season => ({{
                            label: season,
                            data: seasonData[season].map(d => ({{ x: d.grace, y: d.model }})),
                            backgroundColor: seasonColors[season] + '80',
                            borderColor: seasonColors[season],
                            borderWidth: 1,
                            pointRadius: 3
                        }}))
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                            intersect: false,
                            mode: 'index'
                        }},
                        plugins: {{
                            legend: {{
                                display: true,
                                position: 'top'
                            }},
                            tooltip: {{
                                mode: 'index',
                                intersect: false
                            }}
                        }},
                        scales: {{
                            x: {{
                                title: {{
                                    display: true,
                                    text: 'GRACE TWS Anomaly (cm)'
                                }}
                            }},
                            y: {{
                                title: {{
                                    display: true,
                                    text: 'Model TWS Anomaly (cm)'
                                }}
                            }}
                        }}
                    }}
                }});
            }}

            initClimatologyChart() {{
                const ctx = document.getElementById('climatologyChart').getContext('2d');
                const scatterData = this.data.scatter_data || [];
                
                // Group by month for climatology
                const monthlyData = {{}};
                scatterData.forEach(d => {{
                    if (!monthlyData[d.month]) {{
                        monthlyData[d.month] = {{ grace: [], model: [] }};
                    }}
                    monthlyData[d.month].grace.push(d.grace);
                    monthlyData[d.month].model.push(d.model);
                }});

                const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
                
                const graceClimatology = [];
                const modelClimatology = [];
                
                for (let i = 1; i <= 12; i++) {{
                    if (monthlyData[i]) {{
                        graceClimatology.push(monthlyData[i].grace.reduce((a, b) => a + b, 0) / monthlyData[i].grace.length);
                        modelClimatology.push(monthlyData[i].model.reduce((a, b) => a + b, 0) / monthlyData[i].model.length);
                    }} else {{
                        graceClimatology.push(0);
                        modelClimatology.push(0);
                    }}
                }}

                this.charts.climatology = new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        labels: months,
                        datasets: [
                            {{
                                label: 'GRACE Climatology',
                                data: graceClimatology,
                                borderColor: '#dc3545',
                                backgroundColor: 'rgba(220, 53, 69, 0.1)',
                                borderWidth: 3,
                                pointRadius: 6,
                                fill: false
                            }},
                            {{
                                label: 'Model Climatology',
                                data: modelClimatology,
                                borderColor: '#28a745',
                                backgroundColor: 'rgba(40, 167, 69, 0.1)',
                                borderWidth: 3,
                                pointRadius: 6,
                                fill: false
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                                intersect: false,
                                mode: 'index'
                            }},                        
                        plugins: {{
                            legend: {{
                                display: true,
                                position: 'top'
                            }}
                        }},
                    scales: {{
                        x: {{
                            title: {{
                                display: true,
                                text: 'Month'
                            }},
                        }},
                        y: {{
                            title: {{
                                display: true,
                                text: 'Mean Anomaly (cm)'
                            }}
                        }}
                    }}
                    }}
                }});
            }}

            initTrendsChart() {{
                const ctx = document.getElementById('trendsChart').getContext('2d');
                const trendData = this.data.trend_data || [];
                
                this.charts.trends = new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        datasets: [
                            {{
                                label: 'GRACE Annual Mean',
                                data: trendData.map(d => ({{ x: new Date(d.year, 0, 1), y: d.grace }})),
                                borderColor: '#dc3545',
                                backgroundColor: 'rgba(220, 53, 69, 0.1)',
                                borderWidth: 3,
                                pointRadius: 6,
                                pointHoverRadius: 8
                            }},
                            {{
                                label: 'Model Annual Mean',
                                data: trendData.map(d => ({{ x: new Date(d.year, 0, 1), y: d.model }})),
                                borderColor: '#28a745',
                                backgroundColor: 'rgba(40, 167, 69, 0.1)',
                                borderWidth: 3,
                                pointRadius: 6,
                                pointHoverRadius: 8
                            }},
                            {{
                                label: 'GRACE Trend Line',
                                data: this.calculateAnnualTrendLine('grace'),
                                type: 'line',
                                borderColor: 'rgba(220, 53, 69, 0.5)',
                                borderWidth: 2,
                                borderDash: [8, 4],
                                pointRadius: 0,
                                fill: false
                            }},
                            {{
                                label: 'Model Trend Line', 
                                data: this.calculateAnnualTrendLine('model'),
                                type: 'line',
                                borderColor: 'rgba(40, 167, 69, 0.5)',
                                borderWidth: 2,
                                borderDash: [8, 4],
                                pointRadius: 0,
                                fill: false
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                            intersect: false,
                            mode: 'nearest'
                        }},                        
                        plugins: {{
                            legend: {{
                                display: true,
                                position: 'top'
                            }}
                        }},
                        scales: {{
                            x: {{
                                type: 'time',
                                time: {{
                                    unit: 'year',
                                    displayFormats: {{
                                        year: 'yyyy'
                                    }}
                                }},
                                title: {{
                                    display: true,
                                    text: 'Year'
                                }}
                            }},
                            y: {{
                                title: {{
                                    display: true,
                                    text: 'Annual Mean Anomaly (cm)'
                                }}
                            }}
                        }}
                    }}
                }});
            }}

            initRollingChart() {{
                const ctx = document.getElementById('rollingChart').getContext('2d');
                const timeSeries = this.data.time_series || [];
                
                this.charts.rolling = new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        datasets: [
                            {{
                                label: '12-Month Rolling Correlation',
                                data: timeSeries.map(d => ({{ x: new Date(d.date), y: d.correlation }})).filter(d => d.y !== null),
                                borderColor: '#007bff',
                                backgroundColor: 'rgba(0, 123, 255, 0.1)',
                                borderWidth: 2,
                                pointRadius: 0,
                                pointHoverRadius: 4,
                                fill: true
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {{
                            intersect: false,
                            mode: 'index'
                        }},
                        plugins: {{
                            legend: {{
                                display: false
                            }}
                        }},
                        scales: {{
                            x: {{
                                type: 'time',
                                time: {{
                                    unit: 'year',
                                    displayFormats: {{
                                        year: 'yyyy',
                                        month: 'MMM yyyy'
                                    }},
                                    tooltipFormat: 'MMM yyyy'
                                }},
                                title: {{
                                    display: true,
                                    text: 'Year'
                                }}
                            }},
                            y: {{
                                title: {{
                                    display: true,
                                    text: 'Rolling Correlation'
                                }},
                                min: -1,
                                max: 1
                            }}
                        }}
                    }}
                }});
            }}

            bindEvents() {{
                document.querySelectorAll('.research-tab').forEach(tab => {{
                    tab.addEventListener('click', (e) => {{
                        // Update active tab
                        document.querySelectorAll('.research-tab').forEach(t => t.classList.remove('active'));
                        e.target.classList.add('active');
                        
                        // Hide all tab contents
                        document.querySelectorAll('.tab-content').forEach(content => {{
                            content.classList.remove('active');
                        }});
                        
                        // Show selected tab content
                        const tabId = e.target.dataset.tab + '-tab';
                        document.getElementById(tabId).classList.add('active');
                        
                        this.currentTab = e.target.dataset.tab;
                        
                        // Resize charts after tab switch
                        setTimeout(() => {{
                            Object.values(this.charts).forEach(chart => {{
                                if (chart) chart.resize();
                            }});
                        }}, 100);
                    }});
                }});
                // Reset zoom buttons
                document.getElementById('resetTimeSeriesZoom')?.addEventListener('click', () => {{
                    if (this.charts.monthly) {{
                        this.charts.monthly.resetZoom();
                    }}
                }});

                document.getElementById('resetScatterZoom')?.addEventListener('click', () => {{
                    if (this.charts.monthlyScatter) {{
                        this.charts.monthlyScatter.resetZoom();
                    }}
                }});
                document.getElementById('resetResidualZoom')?.addEventListener('click', () => {{
                    if (this.charts.residual) {{
                        this.charts.residual.resetZoom();
                    }}
                }});
            }}
        }}

        document.addEventListener('DOMContentLoaded', () => {{
            new ValidationDashboard();
        }});
    </script>
</body>
</html>'''

# --------------------------- Main Orchestrator ---------------------------

def main():
    cfg, _ = load_config()

    # Input paths
    grace_vs_wsfs_dir = Path(get_input("grace_vs_wsfs_dir"))
    output_dir = Path(get_output("grace_vs_wsfs_dir"))

    # Reset output directory
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(output_dir / "grace_vs_wsfs.log", level="INFO")
    logging.info("GRACE vs WSFS validation analysis started")

    # Define input file paths
    grace_file = grace_vs_wsfs_dir / "finland_grace_data.csv"
    model_total_storage_file = grace_vs_wsfs_dir / "wsfs_all_storages_cm.csv"
    model_groundwater_file = grace_vs_wsfs_dir / "wsfs_upper_and_lower_storage_cm.csv"

    # Check if files exist
    required_files = [grace_file, model_total_storage_file]
    missing_files = [f for f in required_files if not f.exists()]
    
    if missing_files:
        logging.error(f"Missing required files: {missing_files}")
        return

    try:
        # Load GRACE data
        logging.info("Loading GRACE data...")
        grace_data = load_grace_data(grace_file)

        # Calculate model anomalies for total water storage
        logging.info("Calculating model total water storage anomalies...")
        model_tws_data = calculate_model_anomalies(
            model_total_storage_file, 
            "all_storages_cm", 
            BASELINE_PERIOD
        )

        # Optional: Calculate groundwater anomalies if file exists
        model_gw_data = None
        if model_groundwater_file.exists():
            logging.info("Calculating model groundwater storage anomalies...")
            model_gw_data = calculate_model_anomalies(
                model_groundwater_file,
                "upper_and_lower_storage_cm",
                BASELINE_PERIOD
            )

        # Perform validation analysis
        logging.info("Performing validation analysis...")
        validation_results = perform_validation_analysis(
            grace_data, model_tws_data,
            grace_col="water_thickness", 
            model_col="anomaly"
        )

        # Save processed data and results
        grace_data.to_csv(output_dir / "grace_processed.csv")
        model_tws_data.to_csv(output_dir / "model_tws_anomalies.csv")
        
        if model_gw_data is not None:
            model_gw_data.to_csv(output_dir / "model_gw_anomalies.csv")

        # Save validation results to JSON
        with open(output_dir / "validation_results.json", 'w') as f:
            # Convert DataFrames to JSON-serializable format
            results_to_save = validation_results.copy()
            if 'rolling_correlation' in results_to_save:
                results_to_save['rolling_correlation'] = results_to_save['rolling_correlation'].to_dict('records')
            if 'trends' in results_to_save and 'annual_data' in results_to_save['trends']:
                results_to_save['trends']['annual_data'] = results_to_save['trends']['annual_data'].to_dict('records')
            
            json.dump(results_to_save, f, indent=2, default=str)

        # Generate dashboard
        dashboard_html = output_dir / "grace_vs_wsfs_dashboard.html"
        generate_grace_wsfs_dashboard(grace_data, model_tws_data, validation_results, dashboard_html)

        # Print summary statistics
        overall_metrics = validation_results.get("overall", {})
        logging.info("=== VALIDATION SUMMARY ===")
        logging.info(f"Overall Correlation: {overall_metrics.get('correlation', 0):.3f}")
        logging.info(f"R²: {overall_metrics.get('r_squared', 0):.3f}")
        logging.info(f"RMSE: {overall_metrics.get('rmse', 0):.2f} cm")
        logging.info(f"Bias: {overall_metrics.get('bias', 0):.2f} cm")
        logging.info(f"Data Points: {overall_metrics.get('n_points', 0)}")

        # Seasonal summary
        seasonal = validation_results.get("seasonal", {})
        if seasonal:
            logging.info("=== SEASONAL PERFORMANCE ===")
            for season, metrics in seasonal.items():
                logging.info(f"{season}: r={metrics['correlation']:.3f}, RMSE={metrics['rmse']:.2f}cm")

        # Trend summary
        trends = validation_results.get("trends", {})
        if trends:
            logging.info("=== TREND ANALYSIS ===")
            model_trend = trends['model']
            grace_trend = trends['grace'] 
            logging.info(f"Model: {model_trend['slope']:.3f} cm/year ({model_trend['trend']}, p={model_trend['p_value']:.3f})")
            logging.info(f"GRACE: {grace_trend['slope']:.3f} cm/year ({grace_trend['trend']}, p={grace_trend['p_value']:.3f})")

        logging.info("Done - Generated GRACE vs WSFS validation dashboard")

    except Exception as e:
        logging.error(f"Error in validation analysis: {e}")
        raise

if __name__ == "__main__":
    main()