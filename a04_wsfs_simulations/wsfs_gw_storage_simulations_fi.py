"""
================================================================================
FINLAND GROUNDWATER RESOURCES DASHBOARD GENERATOR
================================================================================
WSFS-O Semi-Distributed Hydrological Model Analysis Dashboard

Purpose: Generate an interactive HTML dashboard for groundwater trend analysis
Author: [Meseret Menberu]
Version: 1.0
Last Updated: 2025

Description:
    This script analyzes WSFS-O model output data to generate a professional
    web-based dashboard showing groundwater storage trends, statistics, and
    visualizations. The dashboard is fully self-contained (single HTML file)
    and can be easily deployed to GitHub Pages or geo-hub platforms.

Key Features:
    - Mann-Kendall trend analysis (overall, decadal, seasonal)
    - Interactive Chart.js visualizations
    - Climatology view with percentile ranges
    - SDG 6.6.1 indicator calculation
    - Responsive design for all devices
    - Single-file deployment (no external dependencies except CDN libraries)

================================================================================
"""

# ============================================================================
# 1. IMPORTS
# ============================================================================
import pandas as pd
import json
from datetime import datetime
import pymannkendall as mk
from scipy import stats
from shared.config import get_input, get_output
import warnings

warnings.filterwarnings("ignore")


# ============================================================================
# 2. CONFIGURATION - CUSTOMIZE HERE
# ============================================================================
"""
This section contains all customizable parameters for the dashboard.
Modify these values to adjust thresholds, colors, or analysis parameters.
"""

class DashboardConfig:
    """
    Central configuration for the groundwater dashboard.
    All customizable parameters are defined here for easy maintenance.
    """
    
    # --- Analysis Parameters ---
    MIN_MONTHS_FOR_TREND = 60      # Minimum months needed for reliable decadal trend
    MIN_SEASONAL_YEARS = 10        # Minimum years needed for seasonal analysis
    MIN_DATA_POINTS = 10           # Minimum data points for Mann-Kendall test
    CURRENT_STATUS_MIN_MONTHS = 5  # Minimum historical months for status comparison
    
    # --- Color Palette (Easy Theme Customization) ---
    COLORS = {
        'primary': '#2563eb',        # Blue - main brand color
        'primary_dark': '#1e40af',   # Dark blue
        'accent': '#0891b2',         # Cyan - accent color
        'success': '#059669',        # Green - positive trends, above baseline
        'warning': '#dc2626',        # Red - negative trends, below baseline
        'gray_50': '#f9fafb',        # Very light gray - backgrounds
        'gray_200': '#e5e7eb',       # Light gray - borders
        'gray_500': '#6b7280',       # Medium gray - secondary text
        'gray_700': '#374151',       # Dark gray - text
        'gray_900': '#111827',       # Almost black - primary text
    }
    
    # --- Chart Configuration ---
    CHART_HEIGHT = 480              # Main chart height in pixels
    CHART_ANIMATION_DURATION = 750  # Animation duration in milliseconds
    
    # --- Model Information ---
    MODEL_NAME = "WSFS-O Semi-Distributed Hydrological Model"
    BASELINE_DATE = "August 1, 1961"
    DOMAIN = "Finland"
    RESOLUTION = "Watershed"
    
    # --- Significance Thresholds ---
    SIGNIFICANCE_HIGH = 0.01        # p-value threshold for high significance
    SIGNIFICANCE_MODERATE = 0.05    # p-value threshold for moderate significance
    
    # --- Status Categories (Percentile Thresholds) ---
    STATUS_THRESHOLDS = {
        'extremely_dry': (0, 10),
        'below_normal': (10, 25),
        'normal': (25, 75),
        'above_normal': (75, 90),
        'extremely_wet': (90, 100)
    }


# ============================================================================
# 3. DATA LOADING & PREPARATION
# ============================================================================

def load_and_prepare_data(csv_file):
    """
    Load and prepare groundwater data from WSFS-O model output.
    
    This function reads the CSV file, processes dates, and adds temporal
    columns needed for analysis (year, month, day of year).
    
    Parameters:
    -----------
    csv_file : str
        Path to the WSFS-O model output CSV file
        Expected columns: 'Date', 'total_gw_storage_mm'
    
    Returns:
    --------
    pandas.DataFrame
        Prepared dataframe with datetime index and temporal columns
        
    Notes:
    ------
    - Date column is converted to datetime and set as index
    - Groundwater storage is renamed to 'groundwater_mm' for clarity
    - Adds: year, month, day_of_year columns for temporal analysis
    """
    print("=" * 80)
    print("LOADING DATA")
    print("=" * 80)
    
    # Load CSV file
    df = pd.read_csv(csv_file)
    print(f"✓ CSV file loaded: {csv_file}")
    
    # Process dates
    df["Date"] = pd.to_datetime(df["Date"])
    df["groundwater_mm"] = df["total_gw_storage_mm"]
    df.set_index("Date", inplace=True)
    
    # Add temporal columns for analysis
    df["year"] = df.index.year
    df["month"] = df.index.month
    df["day_of_year"] = df.index.dayofyear
    
    # Print summary
    print(f"✓ WSFS-O Data Loaded: {len(df):,} daily records")
    print(f"✓ Period: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    print(f"✓ Years covered: {df.index.year.max() - df.index.year.min()} years")
    print()
    
    return df


# ============================================================================
# 4. HELPER FUNCTIONS
# ============================================================================

def get_status_category(percentile):
    """
    Categorize groundwater status based on historical percentile.
    
    Parameters:
    -----------
    percentile : float
        Percentile value (0-100) compared to historical data
    
    Returns:
    --------
    str
        Status category: 'Extremely Dry', 'Below Normal', 'Normal',
        'Above Normal', or 'Extremely Wet'
    """
    thresholds = DashboardConfig.STATUS_THRESHOLDS
    
    if percentile < thresholds['extremely_dry'][1]:
        return "Extremely Dry"
    elif percentile < thresholds['below_normal'][1]:
        return "Below Normal"
    elif percentile < thresholds['normal'][1]:
        return "Normal"
    elif percentile < thresholds['above_normal'][1]:
        return "Above Normal"
    else:
        return "Extremely Wet"


def get_significance_level(p_value):
    """
    Determine significance level based on p-value.
    
    Parameters:
    -----------
    p_value : float
        P-value from statistical test
    
    Returns:
    --------
    str
        'High', 'Moderate', or 'Low' significance
    """
    if p_value < DashboardConfig.SIGNIFICANCE_HIGH:
        return "High"
    elif p_value < DashboardConfig.SIGNIFICANCE_MODERATE:
        return "Moderate"
    else:
        return "Low"


# ============================================================================
# 5. STATISTICAL ANALYSIS
# ============================================================================

def perform_streamlined_analysis(df):
    """
    Perform comprehensive trend analysis on groundwater data.
    
    This is the main analysis function that performs:
    - Overall trend analysis (full time period)
    - Decadal trend analysis
    - Seasonal trend analysis
    - Annual aggregation
    - Current status calculation
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Prepared groundwater data with datetime index
    
    Returns:
    --------
    dict
        Complete analysis results including trends, statistics, and metadata
    """
    print("=" * 80)
    print("PERFORMING STATISTICAL ANALYSIS")
    print("=" * 80)
    
    # --- Data Preparation ---
    monthly_data = df["groundwater_mm"].resample("M").mean()
    start_year = df.index.year.min()
    end_year = df.index.year.max()
    
    print(f"✓ Monthly aggregation complete: {len(monthly_data)} months")
    
    # --- Generate Decade Intervals ---
    decades = []
    decade_start = (start_year // 10) * 10
    while decade_start <= end_year:
        decade_end = min(decade_start + 9, end_year)
        if decade_end - decade_start >= 4:  # Need at least 5 years
            decades.append({
                "label": f"{decade_start}s",
                "start": decade_start,
                "end": decade_end
            })
        decade_start += 10
    
    print(f"✓ Decade intervals generated: {len(decades)} decades")
    
    # --- Initialize Results Structure ---
    results = {
        "metadata": {
            "model": DashboardConfig.MODEL_NAME,
            "baseline": DashboardConfig.BASELINE_DATE,
            "units": "mm relative to baseline",
            "data_quality": {
                "temporal_coverage": f"{start_year}-{end_year}",
                "total_observations": len(df),
                "monthly_observations": len(monthly_data),
            },
        },
        "decades": {},
        "overall": {},
        "seasonal": {},
        "annual": {},
        "current_status": {},
        "summary_insights": [],
    }
    
    # ========================================================================
    # OVERALL TREND ANALYSIS (Full Period)
    # ========================================================================
    if len(monthly_data.dropna()) >= DashboardConfig.MIN_DATA_POINTS:
        mk_result = mk.original_test(monthly_data.dropna())
        results["overall"] = {
            "trend": mk_result.trend,
            "slope": float(mk_result.slope) * 12,  # Convert to annual
            "slope_monthly": float(mk_result.slope),
            "p_value": float(mk_result.p),
            "significance": get_significance_level(mk_result.p),
            "tau": float(mk_result.Tau),
            "period": f"{monthly_data.index.min().year}-{monthly_data.index.max().year}",
        }
        
        # Generate Summary Insight
        if results["overall"]["significance"] in ["High", "Moderate"]:
            direction = "increasing" if results["overall"]["trend"] == "increasing" else "decreasing"
            slope_value = results["overall"]["slope"]
            results["summary_insights"].append(
                f"The relative groundwater storage in Finland has shown a statistically significant <strong>{direction}</strong> trend since {start_year} ({slope_value:+.2f} mm/year overall)."
            )
    else:
        results["overall"] = {
            "trend": "no trend",
            "slope": 0.0,
            "slope_monthly": 0.0,
            "p_value": 1.0,
            "significance": "Low",
            "tau": 0.0,
            "period": f"{start_year}-{end_year}",
        }
    
    print(f"✓ Overall trend: {results['overall']['trend']} ({results['overall']['significance']} significance)")
    
    # ========================================================================
    # DECADAL TREND ANALYSIS
    # ========================================================================
    notable_decades = []
    
    for decade_info in decades:
        decade_label = decade_info["label"]
        decade_start = decade_info["start"]
        decade_end = decade_info["end"]
        
        # Filter data for decade
        decade_monthly = monthly_data[
            (monthly_data.index.year >= decade_start) &
            (monthly_data.index.year <= decade_end)
        ].dropna()
        
        if len(decade_monthly) >= DashboardConfig.MIN_MONTHS_FOR_TREND:
            mk_result = mk.original_test(decade_monthly)
            results["decades"][decade_label] = {
                "trend": mk_result.trend,
                "slope": float(mk_result.slope) * 12,  # Convert to annual
                "slope_monthly": float(mk_result.slope),
                "p_value": float(mk_result.p),
                "significance": get_significance_level(mk_result.p),
                "tau": float(mk_result.Tau),
                "mean": float(decade_monthly.mean()),
                "std": float(decade_monthly.std()),
                "min": float(decade_monthly.min()),
                "max": float(decade_monthly.max()),
                "n_months": len(decade_monthly),
                "period": f"{decade_start}-{min(decade_end, end_year)}",
            }
            
            # Collect notable trends
            if (mk_result.trend in ["increasing", "decreasing"] and 
                mk_result.p < 0.05 and abs(mk_result.slope * 12) > 0.5):
                notable_decades.append(
                    f"{mk_result.trend} during the <strong>{decade_label}</strong> ({mk_result.slope * 12:.2f} mm/year)"
                )
        else:
            results["decades"][decade_label] = {
                "status": "Insufficient Data",
                "n_months": len(decade_monthly),
                "period": f"{decade_start}-{min(decade_end, end_year)}",
            }
    
    print(f"✓ Decadal analysis complete: {len(results['decades'])} decades analyzed")
    
    # Add decade trends to Summary Insights
    if notable_decades:
        results["summary_insights"].append(
            f"<strong>Decade trends:</strong> Most rapid " + ", ".join(notable_decades) + "."
        )
    
    # ========================================================================
    # SEASONAL TREND ANALYSIS
    # ========================================================================
    seasons = {
        "Winter": [12, 1, 2],
        "Spring": [3, 4, 5],
        "Summer": [6, 7, 8],
        "Autumn": [9, 10, 11],
    }
    
    for season_name, months in seasons.items():
        seasonal_data = monthly_data[monthly_data.index.month.isin(months)].dropna()
        
        if len(seasonal_data) >= (DashboardConfig.MIN_SEASONAL_YEARS * 3):
            seasonal_mk = mk.original_test(seasonal_data)
            results["seasonal"][season_name.lower()] = {
                "trend": seasonal_mk.trend,
                "slope": float(seasonal_mk.slope),
                "p_value": float(seasonal_mk.p),
                "significance": get_significance_level(seasonal_mk.p),
                "mean": float(seasonal_data.mean()),
                "std": float(seasonal_data.std()),
                "n_observations": len(seasonal_data),
            }
    
    print(f"✓ Seasonal analysis complete: {len(results['seasonal'])} seasons analyzed")
    
    # ========================================================================
    # ANNUAL AGGREGATION
    # ========================================================================
    annual_data = df["groundwater_mm"].resample("Y").mean().dropna()
    
    if len(annual_data) >= DashboardConfig.MIN_DATA_POINTS:
        annual_mk = mk.original_test(annual_data)
        results["annual"] = {
            "trend": annual_mk.trend,
            "slope": float(annual_mk.slope),
            "p_value": float(annual_mk.p),
            "significance": get_significance_level(annual_mk.p),
            "data": [
                {"year": int(date.year), "value": float(value)}
                for date, value in annual_data.items()
            ],
        }
    else:
        results["annual"] = {
            "trend": "no trend",
            "slope": 0.0,
            "p_value": 1.0,
            "significance": "Low",
            "data": [],
        }
    
    print(f"✓ Annual aggregation complete: {len(annual_data)} years")
    
    # ========================================================================
    # CURRENT STATUS CALCULATION
    # ========================================================================
    today = datetime.now()
    
    if len(monthly_data.dropna()) > 0:
        current_year = today.year
        current_month = today.month
        
        try:
            current_value = monthly_data.loc[f"{current_year}-{current_month:02d}"]
            current_date = pd.Timestamp(current_year, current_month, 1)
            
            historical_same_month = monthly_data[
                (monthly_data.index.month == current_month) &
                (monthly_data.index.year < current_year)
            ].dropna()
            
            if len(historical_same_month) >= DashboardConfig.CURRENT_STATUS_MIN_MONTHS:
                current_percentile = stats.percentileofscore(historical_same_month, current_value)
                results["current_status"] = {
                    "date": current_date.strftime("%Y-%m"),
                    "value": float(current_value),
                    "percentile": float(current_percentile),
                    "category": get_status_category(current_percentile),
                    "is_current": True,
                    "comparison_basis": f'{len(historical_same_month)} years of {current_date.strftime("%B")} data',
                }
                
                results["summary_insights"].append(
                    f"<strong>Current status:</strong> Relative groundwater storage ({current_date.strftime('%B %Y')}) is <strong>{results['current_status']['category']}</strong> compared to {len(historical_same_month)} previous {current_date.strftime('%B')}s."
                )
                results["summary_insights"].append(
                    "<strong>Key periods:</strong> Finland had less groundwater storage than usual in the 60s and 70s, and it happened again a few times into the 2000s. But since the 80s, Finland generally had more water stored underground than back in 1961."
                )
                results["summary_insights"].append(
                    "<strong>Climate resilience:</strong> Despite recent declining trend, Finland's groundwater shows overall recovery and improved groundwater recharge relative to 1961 baseline."
                )
            else:
                results["current_status"] = {
                    "status": "Insufficient Historical Data",
                    "date": current_date.strftime("%Y-%m"),
                    "value": float(current_value),
                    "note": f'Only {len(historical_same_month)} years of historical {current_date.strftime("%B")} data available',
                }
                
        except (KeyError, IndexError):
            # Use most recent available data
            actual_data = monthly_data[monthly_data.index <= today].dropna()
            if len(actual_data) > 0:
                last_date = actual_data.index[-1]
                last_value = actual_data.iloc[-1]
                
                historical_same_month = monthly_data[
                    (monthly_data.index.month == last_date.month) &
                    (monthly_data.index < last_date)
                ].dropna()
                
                if len(historical_same_month) >= DashboardConfig.CURRENT_STATUS_MIN_MONTHS:
                    current_percentile = stats.percentileofscore(historical_same_month, last_value)
                    days_old = (today - last_date).days
                    
                    results["current_status"] = {
                        "date": last_date.strftime("%Y-%m"),
                        "value": float(last_value),
                        "percentile": float(current_percentile),
                        "category": get_status_category(current_percentile),
                        "is_current": False,
                        "days_old": days_old,
                        "note": f"Most recent data ({days_old} days old)",
                    }
                    
                    results["summary_insights"].append(
                        f"Most recent relative groundwater storage ({last_date.strftime('%B %Y')}) were <strong>{results['current_status']['category']}</strong> for that time of year."
                    )
    else:
        results["current_status"] = {"status": "No Data Available"}
    
    print(f"✓ Current status calculated")
    print()
    
    return results


# ============================================================================
# 6. VISUALIZATION DATA PREPARATION
# ============================================================================

def prepare_visualization_data(df):
    """
    Prepare groundwater data for Chart.js visualization.
    
    This function processes the raw data into formats optimized for different
    chart views (monthly, annual, smoothed, and climatology).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Prepared groundwater data with datetime index
    
    Returns:
    --------
    dict
        Visualization data containing:
        - monthly: Monthly averaged data points
        - monthly_smooth: 3-month rolling average
        - annual: Yearly averaged data points
        - climatology: Historical percentiles by day of year (1961-2024)
        - yearly_doy: Recent years data mapped to day of year
    
    Notes:
    ------
    - All timestamps are converted to milliseconds (JavaScript format)
    - Climatology uses day-of-year (1-366) for seasonal patterns
    - Handles leap year day 366 by using day 365 values when needed
    """
    print("=" * 80)
    print("PREPARING VISUALIZATION DATA")
    print("=" * 80)
    
    # --- Monthly Data ---
    monthly = df["groundwater_mm"].resample("M").mean()
    print(f"✓ Monthly aggregation: {len(monthly)} points")
    
    # --- Smoothed Data (3-month rolling average) ---
    monthly_smooth = monthly.rolling(window=3, center=True).mean()
    print(f"✓ Smoothed data (3-month): {len(monthly_smooth.dropna())} points")
    
    # --- Annual Data ---
    annual = df["groundwater_mm"].resample("Y").mean()
    print(f"✓ Annual aggregation: {len(annual)} points")
    
    # ========================================================================
    # CLIMATOLOGY DATA (1961-2024 Reference Period)
    # ========================================================================
    # Calculate historical percentiles for each day of year
    # This creates the "normal range" envelope for the climatology view
    
    ref_df = df[(df.index.year >= 1961) & (df.index.year <= 2024)]
    
    if len(ref_df) > 0:
        # Group by day of year and calculate percentiles
        ref_grouped = ref_df.groupby(ref_df.index.dayofyear)["groundwater_mm"]
        
        climatology = {
            "p5": ref_grouped.quantile(0.05).to_dict(),    # 5th percentile
            "p25": ref_grouped.quantile(0.25).to_dict(),   # 25th percentile
            "median": ref_grouped.median().to_dict(),       # Median (50th)
            "p75": ref_grouped.quantile(0.75).to_dict(),   # 75th percentile
            "p95": ref_grouped.quantile(0.95).to_dict(),   # 95th percentile
            "min": ref_grouped.min().to_dict(),            # Historical minimum
            "max": ref_grouped.max().to_dict(),            # Historical maximum
        }
        
        # Handle leap year day 366 for non-leap years
        # If day 366 doesn't exist, use day 365 value
        for stat_key in climatology:
            if 366 not in climatology[stat_key] and 365 in climatology[stat_key]:
                climatology[stat_key][366] = climatology[stat_key][365]
        
        print(f"✓ Climatology calculated: {len(climatology['median'])} days")
    else:
        climatology = {}
        print("⚠ No data in 1961-2024 period for climatology")
    
    # ========================================================================
    # RECENT YEARS DATA (for overlay on climatology)
    # ========================================================================
    # Prepare current and past 2 years for comparison view
    
    current_year = datetime.now().year
    years_data = {}
    
    for y in [current_year, current_year - 1, current_year - 2]:
        year_data = df[df.index.year == y]
        
        if len(year_data) > 0:
            # Map to day-of-year (1-366)
            year_dict = (
                year_data.groupby(year_data.index.dayofyear)["groundwater_mm"]
                .mean()
                .to_dict()
            )
            
            # Handle day 366 for non-leap years
            if 366 not in year_dict and 365 in year_dict:
                year_dict[366] = year_dict[365]
            
            years_data[str(y)] = year_dict
            print(f"✓ Year {y}: {len(year_dict)} days")
    
    # ========================================================================
    # FORMAT DATA FOR CHART.JS
    # ========================================================================
    # Convert to JavaScript timestamp format (milliseconds since epoch)
    
    viz_data = {
        "monthly": [
            {"x": int(date.timestamp() * 1000), "y": float(value)}
            for date, value in monthly.items()
            if not pd.isna(value)
        ],
        "monthly_smooth": [
            {"x": int(date.timestamp() * 1000), "y": float(value)}
            for date, value in monthly_smooth.items()
            if not pd.isna(value)
        ],
        "annual": [
            {"x": int(date.timestamp() * 1000), "y": float(value)}
            for date, value in annual.items()
            if not pd.isna(value)
        ],
        "climatology": climatology,
        "yearly_doy": years_data,  # Day-of-year data for recent years
    }
    
    print(f"✓ Visualization data prepared")
    print()
    
    return viz_data


# ============================================================================
# 7. SDG INDICATOR CALCULATION
# ============================================================================

def calculate_sdg_indicator(results):
    """
    Calculate SDG 6.6.1 ecosystem health indicator.
    
    SDG 6.6.1 measures the change in water-related ecosystems over time.
    This function interprets the overall groundwater trend as an indicator
    of ecosystem health.
    
    Parameters:
    -----------
    results : dict
        Complete analysis results from perform_streamlined_analysis()
    
    Returns:
    --------
    dict
        SDG indicator containing:
        - status: 'Improving', 'Degrading', or 'Stable'
        - color: Hex color code for visualization
        - description: Human-readable status description
        - change_rate: Rate of change (mm/year)
        - confidence: Statistical confidence level
    
    Notes:
    ------
    - Based on overall trend significance and direction
    - Only significant trends are classified as Improving/Degrading
    - Non-significant trends are classified as Stable
    """
    overall_trend = results["overall"]
    
    # Check if trend is statistically significant
    if overall_trend["significance"] in ["High", "Moderate"]:
        if overall_trend["trend"] == "increasing":
            status = "Improving"
            color = DashboardConfig.COLORS['success']
            description = "Water resources are increasing relative to baseline"
            
        elif overall_trend["trend"] == "decreasing":
            status = "Degrading"
            color = DashboardConfig.COLORS['warning']
            description = "Water resources are declining relative to baseline"
            
        else:
            status = "Stable"
            color = DashboardConfig.COLORS['accent']
            description = "No significant change in water resources"
    else:
        # Low significance = Stable
        status = "Stable"
        color = DashboardConfig.COLORS['gray_500']
        description = "No statistically significant trend detected"
    
    sdg_indicator = {
        "status": status,
        "color": color,
        "description": description,
        "change_rate": overall_trend["slope"],
        "confidence": overall_trend["significance"],
    }
    
    print("=" * 80)
    print("SDG 6.6.1 INDICATOR CALCULATED")
    print("=" * 80)
    print(f"✓ Status: {status}")
    print(f"✓ Change Rate: {overall_trend['slope']:+.2f} mm/year")
    print(f"✓ Confidence: {overall_trend['significance']}")
    print()
    
    return sdg_indicator


# ============================================================================
# 8. HTML GENERATION - HEADER SECTION
# ============================================================================

def create_header_section(analysis_results):
    """
    Create the professional header section with key metrics bar.
    
    Displays:
    - Dashboard title and subtitle
    - Model badges
    - Key metrics: Data Period, Overall Trend, Confidence, Current Status
    - Conflict warning if overall and recent trends oppose
    
    Parameters:
    -----------
    analysis_results : dict
        Complete analysis results from perform_streamlined_analysis()
    
    Returns:
    --------
    str
        HTML string for the header section
    """
    overall = analysis_results["overall"]
    current_status = analysis_results.get("current_status", {})
    
    # --- Determine Trend Direction and Styling ---
    trend_value = overall["slope"]
    trend_class = (
        "trend-positive" if trend_value > 0 
        else "trend-negative" if trend_value < 0 
        else ""
    )
    trend_direction = (
        "Increasing" if overall["trend"] == "increasing"
        else "Decreasing" if overall["trend"] == "decreasing"
        else "Stable"
    )
    
    # --- Check for Conflicting Trends ---
    # Only warn if recent period has sufficient data AND trends oppose
    latest_decade_key = list(analysis_results["decades"].keys())[-1] if analysis_results["decades"] else None
    has_conflict = False
    latest_slope = 0
    conflict_warning = ""
    
    if latest_decade_key and "slope" in analysis_results["decades"][latest_decade_key]:
        latest_decade_data = analysis_results["decades"][latest_decade_key]
        latest_slope = latest_decade_data["slope"]
        n_months = latest_decade_data.get("n_months", 0)
        
        # Only show warning if: 1) trends oppose, and 2) we have enough data (48+ months = 4 years)
        if n_months >= 48 and ((trend_value > 0 and latest_slope < -0.5) or (trend_value < 0 and latest_slope > 0.5)):
            has_conflict = True
            years_of_data = n_months / 12
            conflict_warning = f'<div class="trend-conflict-note" style="margin-top: 8px;">⚠️ Recent {years_of_data:.0f} years show opposite trend ({latest_slope:+.2f} mm/yr) - monitoring needed</div>'
    
    # --- Format Confidence with P-Value ---
    confidence_text = overall["significance"]
    p_value = overall["p_value"]
    
    if p_value < 0.001:
        p_text = "(p < 0.001)"
    elif p_value < 0.01:
        p_text = "(p < 0.01)"
    elif p_value < 0.05:
        p_text = "(p < 0.05)"
    else:
        p_text = f"(p = {p_value:.3f})"
    
    # --- Format Current Status ---
    if "percentile" in current_status:
        status_text = current_status.get("category", "Normal")
        status_percentile = f"({current_status['percentile']:.0f}th %ile)"
    else:
        status_text = current_status.get("status", "N/A")
        status_percentile = ""
    
    # --- Calculate Data Period Years ---
    temporal_coverage = analysis_results["metadata"]["data_quality"]["temporal_coverage"]
    years_text = temporal_coverage.split("-")
    if len(years_text) == 2:
        years_count = int(years_text[1]) - int(years_text[0])
        years_display = f"({years_count} years)"
    else:
        years_display = ""
    
    # --- Generate Header HTML ---
    return f"""
    <header class="header">
        <div class="header-content">
            <div class="header-top">
                <div class="header-title-group">
                    <h1 class="header-title">Finland National Groundwater Resources Monitoring</h1>
                    <p class="header-subtitle">WSFS-O Model Simulation Analysis | Baseline: August 1961 | Relative Groundwater Storage Change</p>
                    <div class="header-badges">
                        <span class="badge badge-primary">WSFS-O MODEL</span>
                        <span class="badge badge-secondary">NATIONAL SIMULATION</span>
                    </div>
                </div>
            </div>
            <div class="metrics-bar">
                <div class="metric">
                    <div class="metric-label">Data Period</div>
                    <div class="metric-value">
                        {temporal_coverage}
                        <span class="metric-unit">{years_display}</span>
                    </div>
                </div>
                <div class="metric">
                    <div class="metric-label">Overall Trend</div>
                    <div class="metric-value {trend_class}">
                        {'+' if trend_value > 0 else ''}{trend_value:.2f}
                        <span class="metric-unit">mm/year</span>
                    </div>
                    <div class="metric-trend {trend_class}">{trend_direction}</div>
                    {conflict_warning}
                </div>
                <div class="metric">
                    <div class="metric-label">Statistical Confidence</div>
                    <div class="metric-value">
                        {confidence_text}
                        <span class="metric-unit">{p_text}</span>
                    </div>
                </div>
                <div class="metric">
                    <div class="metric-label">Current Status</div>
                    <div class="metric-value">
                        {status_text}
                        <span class="metric-unit">{status_percentile}</span>
                    </div>
                </div>
            </div>
        </div>
    </header>
    """


# ============================================================================
# 9. HTML GENERATION - MAIN CHARTS SECTION
# ============================================================================

def create_main_charts_section(sdg_indicator, analysis_results):
    """
    Create the main visualization section with chart and indicator cards.
    
    Includes:
    - Large featured chart with view controls (Monthly/Annual/Smoothed/Climatology)
    - Chart controls (zoom reset, export)
    - SDG 6.6.1 indicator card
    - Statistical summary card
    - Period comparison card
    
    Parameters:
    -----------
    sdg_indicator : dict
        SDG indicator from calculate_sdg_indicator()
    analysis_results : dict
        Complete analysis results
    
    Returns:
    --------
    str
        HTML string for the main charts section
    """
    # --- Get First and Latest Decade Data for Comparison ---
    decades_list = list(analysis_results["decades"].keys())
    
    if decades_list:
        first_decade_key = decades_list[0]
        latest_decade_key = decades_list[-1]
        first_decade_data = analysis_results["decades"][first_decade_key]
        latest_decade_data = analysis_results["decades"][latest_decade_key]
        
        # First decade formatting
        if "slope" in first_decade_data:
            first_slope = first_decade_data["slope"]
            first_trend_class = "trend-positive" if first_slope > 0 else "trend-negative"
            first_slope_text = f"{first_slope:+.2f} mm/yr"
        else:
            first_slope_text = "N/A"
            first_trend_class = ""
        
        # Latest decade formatting
        if "slope" in latest_decade_data:
            latest_slope = latest_decade_data["slope"]
            latest_trend_class = "trend-positive" if latest_slope > 0 else "trend-negative"
            latest_slope_text = f"{latest_slope:+.2f} mm/yr"
        else:
            latest_slope_text = "N/A"
            latest_trend_class = ""
        
        first_period = first_decade_data.get("period", first_decade_key)
        latest_period = latest_decade_data.get("period", latest_decade_key)
    else:
        first_slope_text = "N/A"
        latest_slope_text = "N/A"
        first_trend_class = ""
        latest_trend_class = ""
        first_period = "N/A"
        latest_period = "N/A"
    
    # --- Generate HTML ---
    return f"""
    <div class="main-chart-section">
        <div class="card card-featured">
            <div class="card-header">
                <div class="card-header-left">
                    <h2 class="card-title">Groundwater Storage Relative to 1961 Baseline</h2>
                    <p class="card-subtitle">Monthly averaged from WSFS-O daily simulations, showing monthly, seasonal, decadal variations and long-term trends</p>
                </div>
                <div class="card-header-right">
                    <div class="view-controls">
                        <span class="control-label">View:</span>
                        <div class="btn-group">
                            <button class="btn btn-sm active" onclick="dashboard.setView('monthly')" data-view="monthly">
                                <svg class="btn-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                    <path d="M3 12h18m-9-9v18"/>
                                </svg>
                                Monthly
                            </button>
                            <button class="btn btn-sm" onclick="dashboard.setView('annual')" data-view="annual">
                                <svg class="btn-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                    <rect x="3" y="4" width="18" height="16" rx="2"/>
                                    <path d="M3 10h18"/>
                                </svg>
                                Annual
                            </button>
                            <button class="btn btn-sm" onclick="dashboard.setView('smooth')" data-view="smooth">
                                <svg class="btn-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                    <path d="M22 12c0-5.52-4.48-10-10-10S2 6.48 2 12"/>
                                </svg>
                                Smoothed
                            </button>
                             <button class="btn btn-sm" onclick="dashboard.setView('climatology')" data-view="climatology">
                                <svg class="btn-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                    <path d="M12 3v2m0 14v2M3 12h2m14 0h2M7.5 7.5l1.5 1.5 3-3"/>
                                    <circle cx="12" cy="12" r="9"/>
                                </svg>                             
                                Climatology
                             </button>
                        </div>
                    </div>
                    <div class="chart-actions">
                        <button class="btn-icon-only" onclick="dashboard.resetZoom()" title="Reset zoom">
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M1 1l6 6m0 0V3m0 4H3"/>
                                <path d="M23 23l-6-6m0 0v4m0-4h4"/>
                            </svg>
                        </button>
                        <button class="btn-icon-only" onclick="dashboard.exportChart()" title="Export chart">
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                                <polyline points="7 10 12 15 17 10"/>
                                <line x1="12" y1="15" x2="12" y2="3"/>
                            </svg>
                        </button>
                    </div>
                </div>
            </div>
            <div class="card-body chart-body">
                <div class="chart-container" id="main-chart-container">
                    <canvas id="mainChart"></canvas>
                </div>
                <div class="chart-footer">
                    <div class="chart-legend">
                        <span class="legend-item">
                            <span class="legend-color" style="background: {DashboardConfig.COLORS['success']};"></span>
                            Above baseline
                        </span>
                        <span class="legend-item">
                            <span class="legend-color" style="background: {DashboardConfig.COLORS['warning']};"></span>
                            Below baseline
                        </span>
                        <span class="legend-item">
                            <span class="legend-line"></span>
                            1961 Baseline Reference
                        </span>
                    </div>
                    <div class="chart-info">
                        <span class="info-text">• Scroll to zoom • Click legend to hide/show</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    <div class="indicators-section">
        <div class="grid grid-3col">
            <div class="card">
                <div class="card-header">
                    <h2 class="card-title">SDG 6.6.1 Indicator</h2>
                </div>
                <div class="card-body">
                    <div class="indicator-content">
                        <div class="indicator-icon" style="background: {sdg_indicator['color']}20; border-color: {sdg_indicator['color']};">
                            <svg width="24" height="24" viewBox="0 0 24 24" fill="{sdg_indicator['color']}" stroke="none">
                                <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/>
                            </svg>
                        </div>
                        <div class="indicator-details">
                            <div class="indicator-label">Ecosystem Status</div>
                            <div class="indicator-value" style="color: {sdg_indicator['color']};">
                                {sdg_indicator['status']}
                            </div>
                            <div class="indicator-description">{sdg_indicator['description']}</div>
                            <div class="indicator-metric">
                                <span class="metric-label">Rate:</span>
                                <span class="metric-value-2">{sdg_indicator['change_rate']:+.2f} mm/yr</span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            <div class="card">
                <div class="card-header">
                    <h2 class="card-title">Statistical Summary</h2>
                </div>
                <div class="card-body">
                    <div class="quick-stats">
                        <div class="stat-item">
                            <span class="stat-label">Mann-Kendall Tau</span>
                            <span class="stat-value">{analysis_results['overall']['tau']:.3f}</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">P-Value</span>
                            <span class="stat-value">{analysis_results['overall']['p_value']:.4f}</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">Monthly Slope</span>
                            <span class="stat-value">{analysis_results['overall']['slope_monthly']:.4f} mm</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">Data Points</span>
                            <span class="stat-value">{analysis_results['metadata']['data_quality']['monthly_observations']}</span>
                        </div>
                    </div>
                </div>
            </div>
            <div class="card">
                <div class="card-header">
                    <h2 class="card-title">Period Comparison</h2>
                </div>
                <div class="card-body">
                    <div class="period-comparison">
                        <div class="period-item">
                            <span class="period-label">First Decade</span>
                            <span class="period-value {first_trend_class}">{first_slope_text}</span>
                            <span class="period-years">{first_period}</span>
                        </div>
                        <div class="period-divider"></div>
                        <div class="period-item">
                            <span class="period-label">Latest Decade</span>
                            <span class="period-value {latest_trend_class}">{latest_slope_text}</span>
                            <span class="period-years">{latest_period}</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """


# ============================================================================
# 10. HTML GENERATION - STATISTICS SECTION
# ============================================================================

def create_statistics_section(analysis_results):
    """
    Create the statistics section with decadal comparison table and seasonal trends.
    
    Includes:
    - Decadal comparison table with trend statistics
    - Seasonal trends grid with visual cards
    - Summary insights list
    
    Parameters:
    -----------
    analysis_results : dict
        Complete analysis results
    
    Returns:
    --------
    str
        HTML string for the statistics section
    """
    # --- Generate Decadal Comparison Table Rows ---
    decade_table_rows = ""
    
    for decade, stats in analysis_results["decades"].items():
        if "status" in stats:
            # Insufficient data row
            decade_table_rows += f"""
                <tr>
                    <td>{stats['period']}</td>
                    <td class="text-center" colspan="4">{stats['status']}</td>
                </tr>
            """
        else:
            # Full statistics row
            significance_stars = (
                "🔴" if stats["p_value"] < 0.001
                else "🔵" if stats["p_value"] < 0.01
                else "🟢" if stats["p_value"] < 0.05
                else ""
            )
            trend_class = f"trend-{stats['trend']}"
            
            decade_table_rows += f"""
                <tr>
                    <td>{stats['period']}</td>
                    <td class="text-center">{stats['mean']:.1f}</td>
                    <td class="text-center">{stats['std']:.1f}</td>
                    <td class="text-center {trend_class}">{stats['slope']:+.2f}</td>
                    <td class="text-center">{significance_stars}</td>
                </tr>
            """
    
    # --- Generate Seasonal Summary Cards ---
    seasonal_cards = ""
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    season_icons = {
        "Winter": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v20M8 6l4-4 4 4M8 18l4 4 4-4M3 12h18M6 9l-3 3 3 3M18 9l3 3-3 3"/></svg>',
        "Spring": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22V8M5 12l7-7 7 7M12 8c0-2-1-3.5-2-5"/></svg>',
        "Summer": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>',
        "Autumn": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 18c0-3-3-3-3-9 0-5-3-8-6-8s-6 3-6 8c0 6-3 6-3 9"/></svg>',
    }
    
    for season in season_order:
        if season.lower() in analysis_results["seasonal"]:
            stats = analysis_results["seasonal"][season.lower()]
            trend_class = f"trend-{stats['trend']}"
            slope_value = stats["slope"]
            
            # Format slope (handle very small values)
            if abs(slope_value) < 0.001:
                slope_display = f"{slope_value:.1e}"
            else:
                slope_display = f"{slope_value:.3f}"
            
            # Format significance
            sig_display = {
                "High": "HIGH (p < 0.01)",
                "Moderate": "MOD (p < 0.05)",
                "Low": "LOW",
            }[stats["significance"]]
            
            seasonal_cards += f"""
                <div class="season-card">
                    <div class="season-icon">{season_icons[season]}</div>
                    <div class="season-name">{season}</div>
                    <div class="season-trend {trend_class}">
                        {slope_display}
                        <span class="season-trend-unit">mm/month</span>
                    </div>
                    <div class="season-significance">{sig_display}</div>
                </div>
            """
        else:
            # No data available for this season
            seasonal_cards += f"""
                <div class="season-card">
                    <div class="season-icon">{season_icons[season]}</div>
                    <div class="season-name">{season}</div>
                    <div class="season-trend trend-no-data">
                        No Data
                    </div>
                </div>
            """
    
    # --- Generate Summary Insights List ---
    summary_insights_html = ""
    for insight in analysis_results["summary_insights"]:
        summary_insights_html += f"<li>{insight}</li>"
    
    if not summary_insights_html:
        summary_insights_html = "<li>No significant insights to report.</li>"
    
    # --- Generate Complete Statistics Section HTML ---
    return f"""
    <div class="grid grid-2col">
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Decadal Comparison</h2>
            </div>
            <div class="card-body">
                <table class="table">
                    <thead>
                        <tr>
                            <th>Period</th>
                            <th class="text-center">Mean (mm)</th>
                            <th class="text-center">Std Dev</th>
                            <th class="text-center">Trend (mm/yr)</th>
                            <th class="text-center">Signif.</th>
                        </tr>
                    </thead>
                    <tbody>
                        {decade_table_rows}
                    </tbody>
                </table>
                <div style="margin-top: var(--space-sm); font-size: var(--text-xs); color: var(--gray-500);">
                    🔴 p < 0.001 | 🔵 p < 0.01 | 🟢 p < 0.05
                </div>
            </div>
        </div>
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Seasonal Trends</h2>
            </div>
            <div class="card-body">
                <div class="seasonal-grid">
                    {seasonal_cards}
                </div>
            </div>
        </div>
    </div>
    
    <div class="card" style="margin-top: var(--space-lg);">
        <div class="card-header">
            <h2 class="card-title">Summary Insights</h2>
        </div>
        <div class="card-body">
            <ul class="insights-list">
                {summary_insights_html}
            </ul>
        </div>
    </div>
    """


# ============================================================================
# 11. HTML GENERATION - INFO PANELS SECTION
# ============================================================================

def create_info_panels_section(analysis_results):
    """
    Create the information panels section.
    
    Three cards displaying:
    - Model Information (WSFS-O details)
    - Data Quality (observation counts, coverage)
    - Current Status (latest groundwater status)
    
    Parameters:
    -----------
    analysis_results : dict
        Complete analysis results
    
    Returns:
    --------
    str
        HTML string for the info panels section
    """
    current_status = analysis_results.get("current_status", {})
    
    return f"""
    <div class="grid grid-3col" style="margin-top: var(--space-lg);">
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Model Information</h2>
            </div>
            <div class="card-body">
                <div class="info-grid">
                    <div class="info-item">
                        <span class="info-label">Model</span>
                        <span class="info-value">WSFS-O</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Type</span>
                        <span class="info-value">Semi-Distributed</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Domain</span>
                        <span class="info-value">{DashboardConfig.DOMAIN}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Resolution</span>
                        <span class="info-value">{DashboardConfig.RESOLUTION}</span>
                    </div>
                </div>
            </div>
        </div>
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Data Quality</h2>
            </div>
            <div class="card-body">
                <div class="info-grid">
                    <div class="info-item">
                        <span class="info-label">Total Records</span>
                        <span class="info-value">{analysis_results['metadata']['data_quality']['total_observations']:,}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Monthly Points</span>
                        <span class="info-value">{analysis_results['metadata']['data_quality']['monthly_observations']}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Coverage</span>
                        <span class="info-value">{analysis_results['metadata']['data_quality']['temporal_coverage']}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Baseline</span>
                        <span class="info-value">{DashboardConfig.BASELINE_DATE}</span>
                    </div>
                </div>
            </div>
        </div>
        <div class="card">
            <div class="card-header">
                <h2 class="card-title">Current Status</h2>
            </div>
            <div class="card-body">
                <div class="info-grid">
                    <div class="info-item">
                        <span class="info-label">Date</span>
                        <span class="info-value">{current_status.get('date', 'N/A')}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Level</span>
                        <span class="info-value">{current_status.get('value', 0):.1f} mm</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Percentile</span>
                        <span class="info-value">{current_status.get('percentile', 0):.0f}%</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Category</span>
                        <span class="info-value">{current_status.get('category', current_status.get('status', 'N/A'))}</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """


# ============================================================================
# 12. HTML GENERATION - FOOTER SECTION
# ============================================================================

def create_footer_section():
    """
    Create the dashboard footer with generation timestamp.
    
    Returns:
    --------
    str
        HTML string for the footer section
    """
    return f"""
    <footer class="footer">
        <div>
            <strong>{DashboardConfig.MODEL_NAME}</strong> | 
            Finland National Groundwater Resources Dashboard | 
            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        </div>
    </footer>
    """


# ============================================================================
# 13. CSS STYLESHEET GENERATION
# ============================================================================

def get_dashboard_styles():
    """
    Generate the complete CSS stylesheet for the dashboard.
    
    This function returns a comprehensive CSS stylesheet that:
    - Uses CSS custom properties (variables) for easy theming
    - Implements a modern, professional design system
    - Ensures responsive design for all screen sizes
    - Provides consistent spacing, typography, and colors
    
    The styles are organized into logical sections:
    1. CSS Variables (colors, spacing, typography, etc.)
    2. Base styles and resets
    3. Layout components (header, container, grid)
    4. Card components
    5. Chart components
    6. Tables and data displays
    7. Responsive breakpoints
    
    Returns:
    --------
    str
        Complete CSS stylesheet wrapped in <style> tags
    
    Notes:
    ------
    - All colors reference DashboardConfig.COLORS
    - Uses CSS Grid for responsive layouts
    - Mobile-first responsive design
    - Consistent spacing scale (8px base unit)
    """
    colors = DashboardConfig.COLORS
    
    return f"""
    <style>
        /* ================================================================
           1. CSS CUSTOM PROPERTIES (VARIABLES)
           ================================================================ */
        :root {{
            /* --- Color Palette --- */
            --primary: {colors['primary']};
            --primary-dark: {colors['primary_dark']};
            --accent: {colors['accent']};
            --success: {colors['success']};
            --warning: {colors['warning']};
            
            /* --- Grayscale --- */
            --gray-50: {colors['gray_50']};
            --gray-200: {colors['gray_200']};
            --gray-500: {colors['gray_500']};
            --gray-700: {colors['gray_700']};
            --gray-900: {colors['gray_900']};
            
            /* --- Spacing Scale (8px base unit) --- */
            --space-xs: 8px;
            --space-sm: 12px;
            --space-md: 16px;
            --space-lg: 24px;
            --space-xl: 32px;
            --space-2xl: 48px;
            
            /* --- Typography Scale --- */
            --text-xs: 12px;
            --text-sm: 14px;
            --text-base: 16px;
            --text-lg: 18px;
            --text-xl: 24px;
            
            /* --- Border Radius --- */
            --radius: 8px;
            --radius-lg: 12px;
            
            /* --- Shadows --- */
            --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.05);
            --shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
            --shadow-lg: 0 4px 12px rgba(0, 0, 0, 0.1);
        }}
        
        /* ================================================================
           2. BASE STYLES & RESET
           ================================================================ */
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--gray-50);
            color: var(--gray-900);
            line-height: 1.5;
            -webkit-font-smoothing: antialiased;
            font-size: var(--text-base);
        }}
        
        /* ================================================================
           3. HEADER SECTION
           ================================================================ */
        .header {{
            background: linear-gradient(to bottom, #ffffff 0%, #f8fafc 100%);
            border-bottom: 1px solid var(--gray-200);
            position: relative;
            top: 0;
            z-index: 100;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        
        .header::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, var(--primary) 0%, var(--accent) 100%);
        }}
        
        .header-content {{
            max-width: 1400px;
            margin: 0 auto;
            padding: var(--space-lg) var(--space-xl);
        }}
        
        .header-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: var(--space-md);
        }}
        
        .header-title-group {{
            flex: 1;
        }}
        
        .header-title {{
            font-size: var(--text-xl);
            font-weight: 700;
            color: var(--gray-900);
            letter-spacing: -0.02em;
            margin-bottom: var(--space-xs);
            line-height: 1.2;
        }}
        
        .header-subtitle {{
            font-size: var(--text-sm);
            color: var(--gray-500);
            font-weight: 400;
        }}
        
        .header-badges {{
            display: flex;
            gap: var(--space-xs);
            margin-top: var(--space-sm);
        }}
        
        .badge {{
            padding: 4px 12px;
            border-radius: 99px;
            font-size: var(--text-xs);
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            transition: all 0.2s ease;
        }}
        
        .badge-primary {{
            background: var(--primary);
            color: white;
        }}
        
        .badge-primary:hover {{
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.3);
            transform: translateY(-1px);
        }}
        
        .badge-secondary {{
            background: var(--gray-200);
            color: var(--gray-700);
        }}
        
        .metrics-bar {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: var(--space-lg);
            padding-top: var(--space-md);
            border-top: 1px solid var(--gray-200);
        }}

        .metric {{
            display: flex;
            flex-direction: column;
            gap: 4px;
            position: relative;
        }}
        
        .metric:not(:last-child)::after {{
            content: '';
            position: absolute;
            right: calc(-1 * var(--space-lg) / 2);
            top: 10%;
            height: 80%;
            width: 1px;
            background: linear-gradient(to bottom, 
                transparent 0%, 
                var(--gray-200) 20%, 
                var(--gray-200) 80%, 
                transparent 100%);
        }}

        .metric-label {{
            font-size: var(--text-xs);
            text-transform: uppercase;
            color: var(--gray-500);
            font-weight: 600;
            letter-spacing: 0.05em;
        }}

        .metric-value {{
            font-size: var(--text-lg);
            font-weight: 700;
            color: var(--gray-900);
            display: flex;
            align-items: baseline;
            gap: var(--space-xs);
        }}

        .metric-unit {{
            font-size: var(--text-xs);
            font-weight: 500;
            color: var(--gray-500);
        }}

        .metric-trend {{
            font-size: var(--text-xs);
            color: var(--gray-500);
            font-weight: 500;
        }}
        
        .trend-conflict-note {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 10px 16px;
            background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
            border: 1px solid #f59e0b;
            border-radius: 8px;
            font-size: var(--text-xs);
            color: #92400e;
            font-weight: 500;
            max-width: fit-content;
            box-shadow: 0 2px 4px rgba(245, 158, 11, 0.1);
        }}

        /* ================================================================
           4. LAYOUT - CONTAINER & GRID
           ================================================================ */
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: var(--space-xl);
        }}
        
        .grid {{
            display: grid;
            gap: var(--space-lg);
        }}
        
        .grid-2col {{
            grid-template-columns: repeat(2, 1fr);
        }}
        
        .grid-3col {{
            grid-template-columns: repeat(3, 1fr);
        }}
        
        /* ================================================================
           5. CARD COMPONENTS
           ================================================================ */
        .card {{
            background: white;
            border-radius: var(--radius-lg);
            border: 1px solid var(--gray-200);
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
            transition: box-shadow 0.2s ease;
        }}
        
        .card:hover {{
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        
        .card-featured {{
            border: 2px solid var(--primary);
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.12);
        }}
        
        .card-featured:hover {{
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.16);
        }}
        
        .card-header {{
            padding: var(--space-lg);
            border-bottom: 1px solid var(--gray-200);
            background: var(--gray-50);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: var(--space-md);
            flex-wrap: wrap;
        }}
        
        .card-featured .card-header {{
            background: white;
            padding: var(--space-lg) var(--space-xl);
        }}
        
        .card-header-left {{
            flex: 1;
            min-width: 280px;
        }}
        
        .card-header-right {{
            display: flex;
            gap: var(--space-md);
            align-items: center;
        }}
        
        .card-title {{
            font-size: var(--text-lg);
            font-weight: 600;
            color: var(--gray-900);
            margin-bottom: 4px;
        }}
        
        .card-subtitle {{
            font-size: var(--text-sm);
            color: var(--gray-500);
        }}
        
        .card-body {{
            padding: var(--space-lg);
        }}
        
        /* ================================================================
           6. CHART CONTROLS & BUTTONS
           ================================================================ */
        .main-chart-section {{
            margin-bottom: var(--space-xl);
        }}
        
        .view-controls {{
            display: flex;
            align-items: center;
            gap: var(--space-sm);
        }}
        
        .control-label {{
            font-size: var(--text-sm);
            color: var(--gray-700);
            font-weight: 500;
        }}
        
        .btn-group {{
            display: inline-flex;
            background: var(--gray-200);
            border-radius: var(--radius);
            padding: 3px;
        }}
        
        .btn-sm {{
            padding: 6px 12px;
            font-size: var(--text-sm);
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 6px;
            border: none;
            background: transparent;
            border-radius: calc(var(--radius) - 3px);
            transition: all 0.2s ease;
            cursor: pointer;
            color: var(--gray-700);
        }}
        
        .btn-sm:hover:not(.active) {{
            background: rgba(255, 255, 255, 0.7);
            transform: translateY(-1px);
        }}
        
        .btn-sm.active {{
            background: white;
            color: var(--primary);
            box-shadow: 0 2px 4px rgba(37, 99, 235, 0.1);
            transform: translateY(-1px);
        }}
        
        .btn-icon {{
            width: 14px;
            height: 14px;
        }}
        
        .chart-actions {{
            display: flex;
            gap: var(--space-xs);
        }}
        
        .btn-icon-only {{
            width: 36px;
            height: 36px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: white;
            border: 1px solid var(--gray-200);
            border-radius: var(--radius);
            cursor: pointer;
            transition: all 0.2s ease;
            color: var(--gray-500);
        }}
        
        .btn-icon-only:hover {{
            background: var(--gray-50);
            border-color: var(--primary);
            color: var(--primary);
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        }}
        
        .btn-icon-only:active {{
            transform: translateY(0);
        }}
        
        /* Focus states for accessibility */
        button:focus-visible,
        .btn-sm:focus-visible,
        .btn-icon-only:focus-visible {{
            outline: 2px solid var(--primary);
            outline-offset: 2px;
        }}
        
        /* ================================================================
           7. CHART COMPONENTS
           ================================================================ */
        .chart-body {{
            padding: 0;
        }}
        
        #main-chart-container {{
            height: {DashboardConfig.CHART_HEIGHT}px;
            padding: var(--space-xl);
            background: #ffffff;
            position: relative;
        }}
        
        .chart-footer {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: var(--space-md) var(--space-xl);
            background: var(--gray-50);
            border-top: 1px solid var(--gray-200);
        }}
        
        .chart-legend {{
            display: flex;
            gap: var(--space-lg);
        }}
        
        .legend-color {{
            width: 24px;
            height: 6px;
            border-radius: 3px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
        }}
        
        .legend-line {{
            width: 24px;
            height: 3px;
            background: var(--gray-900);
        }}
        
        .legend-item {{
            display: flex;
            align-items: center;
            gap: var(--space-xs);
            font-size: var(--text-sm);
            color: var(--gray-700);
            font-weight: 500;
        }}
        
        .chart-info {{
            font-size: var(--text-xs);
            color: var(--gray-500);
        }}
        
        /* ================================================================
           8. INDICATOR COMPONENTS
           ================================================================ */
        .indicators-section {{
            margin-bottom: var(--space-xl);
        }}
        
        .indicator-content {{
            display: flex;
            gap: var(--space-lg);
            align-items: flex-start;
        }}
        
        .indicator-icon {{
            width: 56px;
            height: 56px;
            border-radius: var(--radius);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            border: 2px solid;
            transition: transform 0.2s ease;
        }}
        
        .indicator-content:hover .indicator-icon {{
            transform: scale(1.05);
        }}
        
        .indicator-details {{
            flex: 1;
        }}
        
        .indicator-label {{
            font-size: var(--text-xs);
            color: var(--gray-500);
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.05em;
            margin-bottom: var(--space-xs);
        }}
        
        .indicator-value {{
            font-size: var(--text-xl);
            font-weight: 700;
            margin-bottom: var(--space-xs);
        }}
        
        .indicator-description {{
            font-size: var(--text-sm);
            color: var(--gray-500);
            line-height: 1.5;
            margin-bottom: var(--space-sm);
        }}
        
        .indicator-metric {{
            padding-top: var(--space-sm);
            border-top: 1px solid var(--gray-200);
            font-size: var(--text-sm);
        }}
        
        .metric-label {{
            color: var(--gray-500);
        }}
        
        .metric-value-2 {{
            font-weight: 600;
            color: var(--success);
        }}
        
        /* ================================================================
           9. STATISTICS COMPONENTS
           ================================================================ */
        .quick-stats {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: var(--space-md);
        }}
        
        .stat-item {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: var(--space-sm) 0;
            border-bottom: 1px solid var(--gray-200);
        }}
        
        .stat-label {{
            font-size: var(--text-sm);
            color: var(--gray-500);
        }}
        
        .stat-value {{
            font-size: var(--text-base);
            font-weight: 700;
            color: var(--gray-900);
            font-variant-numeric: tabular-nums;
        }}
        
        .stat-item:last-child {{
            border-bottom: none;
        }}
        
        .period-comparison {{
            display: grid;
            grid-template-columns: 1fr auto 1fr;
            gap: var(--space-lg);
            align-items: center;
        }}
        
        .period-item {{
            text-align: center;
        }}
        
        .period-label {{
            display: block;
            font-size: var(--text-xs);
            color: var(--gray-500);
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.05em;
            margin-bottom: var(--space-xs);
        }}
        
        .period-value {{
            display: block;
            font-size: var(--text-lg);
            font-weight: 700;
            margin-bottom: 4px;
        }}
        
        .period-years {{
            display: block;
            font-size: var(--text-xs);
            color: var(--gray-500);
        }}
        
        .period-divider {{
            width: 1px;
            height: 48px;
            background: var(--gray-200);
        }}
        
        /* ================================================================
           10. TABLE COMPONENTS
           ================================================================ */
        .table {{
            width: 100%;
            border-collapse: collapse;
        }}
        
        .table th {{
            background: var(--gray-50);
            color: var(--gray-700);
            padding: var(--space-sm) var(--space-md);
            text-align: left;
            font-size: var(--text-xs);
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            border-bottom: 2px solid var(--gray-200);
        }}
        
        .table td {{
            padding: var(--space-sm) var(--space-md);
            border-bottom: 1px solid var(--gray-200);
            font-size: var(--text-sm);
        }}
        
        .table tr:hover {{
            background: var(--gray-50);
            transition: background 0.15s ease;
        }}
        
        .text-center {{
            text-align: center;
        }}
        
        .trend-positive,
        .trend-increasing {{
            color: var(--success);
            font-weight: 600;
        }}
        
        .trend-negative,
        .trend-decreasing {{
            color: var(--warning);
            font-weight: 600;
        }}
        
        .trend-no-trend {{
            color: var(--gray-500);
        }}
        
        /* ================================================================
           11. SEASONAL CARDS
           ================================================================ */
        .seasonal-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: var(--space-md);
        }}
        
        .season-card {{
            text-align: center;
            padding: var(--space-lg);
            background: white;
            border-radius: var(--radius);
            border: 1px solid var(--gray-200);
            transition: all 0.2s ease;
        }}
        
        .season-card:hover {{
            border-color: var(--primary);
            box-shadow: 0 4px 8px rgba(37, 99, 235, 0.1);
            transform: translateY(-2px);
        }}
        
        .season-icon {{
            margin-bottom: var(--space-sm);
            color: var(--gray-500);
        }}
        
        .season-icon svg {{
            width: 32px;
            height: 32px;
        }}
        
        .season-name {{
            font-size: var(--text-sm);
            font-weight: 600;
            color: var(--gray-900);
            margin-bottom: var(--space-sm);
        }}
        
        .season-trend {{
            font-size: var(--text-lg);
            font-weight: 700;
            margin-bottom: 4px;
        }}
        
        .season-trend-unit {{
            display: block;
            font-size: var(--text-xs);
            color: var(--gray-500);
            font-weight: 400;
        }}
        
        .season-significance {{
            font-size: var(--text-xs);
            color: var(--gray-500);
            text-transform: uppercase;
            font-weight: 500;
        }}
        
        .trend-no-data {{
            color: var(--gray-500);
        }}
        
        /* ================================================================
           12. INFO PANELS
           ================================================================ */
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: var(--space-md);
        }}
        
        .info-item {{
            display: flex;
            justify-content: space-between;
            padding: var(--space-sm) 0;
            border-bottom: 1px solid var(--gray-200);
        }}
        
        .info-label {{
            font-size: var(--text-sm);
            color: var(--gray-500);
        }}
        
        .info-value {{
            font-size: var(--text-sm);
            font-weight: 600;
            color: var(--gray-900);
        }}
        
        /* ================================================================
           13. INSIGHTS LIST
           ================================================================ */
        .insights-list {{
            padding: 0;
            list-style: none;
        }}
        
        .insights-list li {{
            margin-bottom: var(--space-md);
            padding: var(--space-md);
            padding-left: var(--space-lg);
            background: white;
            border-left: 3px solid var(--accent);
            border-radius: var(--radius);
            line-height: 1.6;
            font-size: var(--text-sm);
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
            transition: all 0.2s ease;
        }}
        
        .insights-list li:hover {{
            border-left-width: 4px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
            transform: translateX(2px);
        }}
        
        .insights-list strong {{
            color: var(--primary);
            font-weight: 600;
        }}
        
        /* ================================================================
           14. FOOTER
           ================================================================ */
        .footer {{
            margin-top: var(--space-2xl);
            padding: var(--space-xl);
            background: linear-gradient(135deg, var(--gray-900) 0%, #1f2937 100%);
            color: var(--gray-500);
            text-align: center;
            font-size: var(--text-xs);
        }}
        
        /* ================================================================
           15. RESPONSIVE DESIGN
           ================================================================ */
        @media (max-width: 1024px) {{
            .metrics-bar {{
                grid-template-columns: repeat(2, 1fr);
            }}
            
            .metric:not(:last-child)::after {{
                display: none;
            }}
            
            .metric:nth-child(odd):not(:last-child)::after {{
                display: block;
            }}
            
            .grid-2col,
            .grid-3col {{
                grid-template-columns: 1fr;
            }}
            
            .seasonal-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
        
        @media (max-width: 640px) {{
            .container {{
                padding: var(--space-md);
            }}
            
            .header-content {{
                padding: var(--space-md);
            }}
            
            .metrics-bar,
            .seasonal-grid {{
                grid-template-columns: 1fr;
            }}
            
            .metric::after {{
                display: none !important;
            }}
            
            #main-chart-container {{
                height: 320px;
                padding: var(--space-md);
            }}
            
            .chart-footer {{
                flex-direction: column;
                align-items: flex-start;
                gap: var(--space-sm);
            }}
        }}
    </style>
    """

# ============================================================================
# 14. JAVASCRIPT GENERATION - CHART FUNCTIONALITY
# ============================================================================

def get_dashboard_javascript(sdg_indicator):
    """
    Generate the complete JavaScript code for dashboard interactivity.
    
    This function creates a comprehensive JavaScript class that handles:
    - Chart initialization and rendering
    - View switching (Monthly/Annual/Smoothed/Climatology)
    - Interactive features (zoom, pan, export)
    - Data formatting for different chart types
    - Responsive chart updates
    
    The JavaScript uses:
    - Chart.js for visualization
    - chartjs-adapter-date-fns for date handling
    - chartjs-plugin-zoom for zoom/pan functionality
    
    Parameters:
    -----------
    sdg_indicator : dict
        SDG indicator data (currently unused in JS, but available for future features)
    
    Returns:
    --------
    str
        Complete JavaScript code as a string
    
    Notes:
    ------
    - Uses ES6 class syntax for clean organization
    - All chart configurations use DashboardConfig colors
    - Handles edge cases (leap years, missing data)
    - Provides smooth animations and transitions
    """
    colors = DashboardConfig.COLORS
    
    return f"""
        // ====================================================================
        // GROUNDWATER DASHBOARD - INTERACTIVE CHART CLASS
        // ====================================================================
        
        class GroundwaterDashboard {{
            // ================================================================
            // 1. INITIALIZATION
            // ================================================================
            
            constructor() {{
                this.currentView = 'monthly';
                this.mainChart = null;
                this.init();
            }}
            
            init() {{
                this.createMainChart();
                this.updateChart();
            }}
            
            // ================================================================
            // 2. CHART CREATION - TIME-BASED VIEWS
            // ================================================================
            
            createMainChart() {{
                /**
                 * Create the main time-based chart (Monthly/Annual/Smoothed views)
                 * Uses Chart.js with time scale on x-axis
                 */
                const ctx = document.getElementById('mainChart').getContext('2d');
                
                this.mainChart = new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        datasets: []
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        animation: {{
                            duration: {DashboardConfig.CHART_ANIMATION_DURATION},
                            easing: 'easeOutQuart'
                        }},
                        interaction: {{
                            intersect: false,
                            mode: 'index'
                        }},
                        plugins: {{
                            zoom: {{
                                pan: {{
                                    enabled: true,
                                    mode: 'x',
                                    threshold: 10
                                }},
                                zoom: {{
                                    wheel: {{
                                        enabled: true,
                                        speed: 0.1
                                    }},
                                    pinch: {{
                                        enabled: true
                                    }},
                                    mode: 'x'
                                }},
                                limits: {{
                                    x: {{min: 'original', max: 'original'}}
                                }}
                            }},
                            legend: {{
                                display: true,
                                position: 'top',
                                align: 'end',
                                labels: {{
                                    padding: 10,
                                    boxWidth: 12,
                                    font: {{
                                        size: 12,
                                        family: 'Inter'
                                    }},
                                    filter: function(legendItem, chartData) {{
                                        const dataset = chartData.datasets[legendItem.datasetIndex];
                                        return !dataset.skipLegend;
                                    }}
                                }}
                            }},
                            tooltip: {{
                                enabled: true,
                                backgroundColor: 'rgba(255, 255, 255, 0.98)',
                                titleColor: '{colors["gray_900"]}',
                                titleFont: {{
                                    size: 13,
                                    family: 'Inter',
                                    weight: '600'
                                }},
                                bodyColor: '{colors["gray_700"]}',
                                bodyFont: {{
                                    size: 12,
                                    family: 'Inter'
                                }},
                                borderColor: '{colors["gray_200"]}',
                                borderWidth: 1,
                                padding: 14,
                                cornerRadius: 8,
                                displayColors: true,
                                callbacks: {{
                                    title: function(context) {{
                                        const date = new Date(context[0].parsed.x);
                                        return date.toLocaleDateString('en-US', {{ 
                                            year: 'numeric', 
                                            month: 'short', 
                                            day: 'numeric' 
                                        }});
                                    }},
                                    label: function(context) {{
                                        let label = context.dataset.label || '';
                                        if (label.includes('(Above Baseline)') || label.includes('(Below Baseline)')) {{
                                            label = label.replace(/ \(Above Baseline\)| \(Below Baseline\)/g, '');
                                        }}
                                        if (label) {{
                                            label += ': ';
                                        }}
                                        const value = context.parsed.y;
                                        label += value.toFixed(2) + ' mm';
                                        
                                        if (value > 0) {{
                                            label += ' (above baseline)';
                                        }} else if (value < 0) {{
                                            label += ' (below baseline)';
                                        }} else {{
                                            label += ' (at baseline)';
                                        }}
                                        
                                        return label;
                                    }}
                                }}
                            }}
                        }},
                        scales: {{
                            x: {{
                                type: 'time',
                                time: {{
                                    unit: 'year',
                                    displayFormats: {{
                                        year: 'yyyy'
                                    }},
                                    tooltipFormat: 'MMM yyyy'
                                }},
                                border: {{
                                    display: true,
                                    color: '#111827',
                                    width: 1
                                }},
                                grid: {{
                                    display: true,
                                    color: 'rgba(229, 231, 235, 0.5)',
                                    lineWidth: 1,
                                }},
                                ticks: {{
                                    font: {{
                                        size: 11,
                                        family: 'Inter',
                                        weight: '500'
                                    }},
                                    color: '{colors["gray_500"]}',
                                    maxRotation: 0
                                }}
                            }},
                            y: {{
                                border: {{
                                    display: true,
                                    color: '#111827',
                                    width: 1
                                }},
                                title: {{
                                    display: true,
                                    text: 'Relative Groundwater Storage (mm)',
                                    font: {{
                                        size: 12,
                                        family: 'Inter',
                                        weight: '600'
                                    }},
                                    color: '{colors["gray_700"]}',
                                    padding: {{ top: 10, bottom: 15 }}
                                }},
                                grid: {{
                                    color: function(context) {{
                                        if (context.tick.value === 0) {{
                                            return 'black';
                                        }}
                                        return 'rgba(229, 231, 235, 0.5)';
                                    }},
                                    lineWidth: function(context) {{
                                        if (context.tick.value === 0) {{
                                            return 2;
                                        }}
                                        return 1;
                                    }},
                                }},
                                ticks: {{
                                    font: {{
                                        size: 11,
                                        family: 'Inter',
                                        weight: '500'
                                    }},
                                    color: '{colors["gray_500"]}',
                                    precision: 1,
                                    callback: function(value) {{
                                        return value + ' mm';
                                    }}
                                }}
                            }}
                        }}
                    }}
                }});
            }}
            
            // ================================================================
            // 3. CHART CREATION - CLIMATOLOGY VIEW
            // ================================================================
            
            createClimatologyChart() {{
                /**
                 * Create the climatology chart (day-of-year based view)
                 * Uses linear scale to show seasonal patterns
                 * Displays percentile ranges and recent years overlay
                 */
                const ctx = document.getElementById('mainChart').getContext('2d');
                
                // Month start days and labels for x-axis
                const monthDays = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];
                const monthLabels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
                
                this.mainChart = new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        datasets: this.createClimatologyDatasets()
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        animation: {{
                            duration: {DashboardConfig.CHART_ANIMATION_DURATION},
                            easing: 'easeOutQuart'
                        }},
                        interaction: {{
                            intersect: false,
                            mode: 'index'
                        }},
                        plugins: {{
                            zoom: {{
                                pan: {{
                                    enabled: true,
                                    mode: 'x',
                                    threshold: 10
                                }},
                                zoom: {{
                                    wheel: {{
                                        enabled: true,
                                        speed: 0.1
                                    }},
                                    pinch: {{
                                        enabled: true
                                    }},
                                    mode: 'x',
                                    onZoomComplete: function({{chart}}) {{
                                        chart.update('none');
                                    }}
                                }},
                                limits: {{
                                    x: {{min: 1, max: 366}}
                                }}
                            }},
                            legend: {{
                                display: true,
                                position: 'top',
                                align: 'end',
                                labels: {{
                                    padding: 10,
                                    boxWidth: 12,
                                    font: {{
                                        size: 12,
                                        family: 'Inter'
                                    }},
                                    filter: function(legendItem, chartData) {{
                                        const dataset = chartData.datasets[legendItem.datasetIndex];
                                        return !dataset.skipLegend;
                                    }}
                                }},
                                onClick: function(e, legendItem, legend) {{
                                    // Custom legend click handler for paired datasets
                                    const chart = legend.chart;
                                    const datasetIndex = legendItem.datasetIndex;
                                    const meta = chart.getDatasetMeta(datasetIndex);
                                    meta.hidden = meta.hidden === null ? !chart.data.datasets[datasetIndex].hidden : null;
                                    
                                    // Toggle paired dataset (fill area)
                                    const pairedIndex = datasetIndex + 1;
                                    if (pairedIndex < chart.data.datasets.length) {{
                                        const pairedDataset = chart.data.datasets[pairedIndex];
                                        if (pairedDataset.skipLegend && pairedDataset.fill === '-1') {{
                                            const pairedMeta = chart.getDatasetMeta(pairedIndex);
                                            pairedMeta.hidden = meta.hidden;
                                        }}
                                    }}
                                    
                                    chart.update();
                                }}
                            }},
                            tooltip: {{
                                enabled: true,
                                backgroundColor: 'rgba(255, 255, 255, 0.98)',
                                titleColor: '{colors["gray_900"]}',
                                titleFont: {{
                                    size: 13,
                                    family: 'Inter',
                                    weight: '600'
                                }},
                                bodyColor: '{colors["gray_700"]}',
                                bodyFont: {{
                                    size: 12,
                                    family: 'Inter'
                                }},
                                borderColor: '{colors["gray_200"]}',
                                borderWidth: 1,
                                padding: 14,
                                cornerRadius: 8,
                                displayColors: true,
                                callbacks: {{
                                    title: function(context) {{
                                        const day = Math.round(context[0].parsed.x);
                                        const date = new Date(2024, 0, day);
                                        return `Day ${{day}} (${{date.toLocaleDateString('en-US', {{ month: 'short', day: 'numeric' }})}})`;
                                    }},
                                    label: function(context) {{
                                        let label = context.dataset.label || '';
                                        if (label) {{
                                            label += ': ';
                                        }}
                                        const value = context.parsed.y;
                                        if (value !== null && value !== undefined) {{
                                            label += value.toFixed(2) + ' mm';
                                        }}
                                        return label;
                                    }}
                                }}
                            }}
                        }},
                        scales: {{
                            x: {{
                                type: 'linear',
                                min: 1,
                                max: 366,
                                border: {{
                                    display: true,
                                    color: '#111827',
                                    width: 1
                                }},
                                grid: {{
                                    display: true,
                                    color: 'rgba(229, 231, 235, 0.5)',
                                    lineWidth: 1,
                                }},
                                ticks: {{
                                    callback: function(value, index, ticks) {{
                                        const range = this.max - this.min;
                                        const val = Math.round(value);
                                        
                                        // Zoomed in view (less than 60 days)
                                        if (range < 60) {{
                                            if (val % 5 === 0) {{
                                                return 'Day ' + val;
                                            }}
                                            return '';
                                        }}
                                        // Medium zoom (2-4 months)
                                        else if (range < 120) {{
                                            for (let i = 0; i < monthDays.length; i++) {{
                                                if (Math.abs(val - monthDays[i]) < 2) {{
                                                    return monthLabels[i];
                                                }}
                                            }}
                                            return '';
                                        }}
                                        // Full year view
                                        else {{
                                            for (let i = 0; i < monthDays.length; i++) {{
                                                if (val === monthDays[i]) {{
                                                    return monthLabels[i];
                                                }}
                                            }}
                                            return '';
                                        }}
                                    }},
                                    font: {{
                                        size: 11,
                                        family: 'Inter',
                                        weight: '500'
                                    }},
                                    color: '{colors["gray_500"]}',
                                    maxRotation: 0,
                                    autoSkip: false
                                }},
                                afterBuildTicks: function(axis) {{
                                    const range = axis.max - axis.min;
                                    
                                    // Full year: use month positions
                                    if (range > 300) {{
                                        axis.ticks = monthDays.map(day => ({{ value: day }}));
                                    }}
                                    // Medium zoom: reasonable intervals
                                    else if (range >= 60) {{
                                        const ticks = [];
                                        const step = Math.ceil(range / 15);
                                        for (let i = Math.ceil(axis.min); i <= Math.floor(axis.max); i += step) {{
                                            ticks.push({{ value: i }});
                                        }}
                                        // Add month starts in range
                                        for (let day of monthDays) {{
                                            if (day >= axis.min && day <= axis.max && !ticks.some(t => t.value === day)) {{
                                                ticks.push({{ value: day }});
                                            }}
                                        }}
                                        axis.ticks = ticks.sort((a, b) => a.value - b.value);
                                    }}
                                }}
                            }},
                            y: {{
                                border: {{
                                    display: true,
                                    color: '#111827',
                                    width: 1
                                }},
                                title: {{
                                    display: true,
                                    text: 'Relative Groundwater Storage (mm)',
                                    font: {{
                                        size: 12,
                                        family: 'Inter',
                                        weight: '600'
                                    }},
                                    color: '{colors["gray_700"]}',
                                    padding: {{ top: 10, bottom: 15 }}
                                }},
                                grid: {{
                                    color: function(context) {{
                                        if (context.tick.value === 0) {{
                                            return 'black';
                                        }}
                                        return 'rgba(229, 231, 235, 0.5)';
                                    }},
                                    lineWidth: function(context) {{
                                        if (context.tick.value === 0) {{
                                            return 2;
                                        }}
                                        return 1;
                                    }},
                                }},
                                ticks: {{
                                    font: {{
                                        size: 11,
                                        family: 'Inter',
                                        weight: '500'
                                    }},
                                    color: '{colors["gray_500"]}',
                                    precision: 1,
                                    callback: function(value) {{
                                        return value + ' mm';
                                    }}
                                }}
                            }}
                        }}
                    }}
                }});
            }}
            
            // ================================================================
            // 4. DATASET CREATION - COLORED TIME SERIES
            // ================================================================
            
            createColoredDatasets(data, baseLabel) {{
                /**
                 * Split data into above/below baseline for color coding
                 * Green for above baseline, Red for below baseline
                 */
                const aboveBaseline = [];
                const belowBaseline = [];
                
                data.forEach(point => {{
                    if (point.y >= 0) {{
                        aboveBaseline.push(point);
                        belowBaseline.push({{x: point.x, y: null}});
                    }} else {{
                        belowBaseline.push(point);
                        aboveBaseline.push({{x: point.x, y: null}});
                    }}
                }});
                
                return [
                    {{
                        label: `${{baseLabel}} (Above Baseline)`,
                        data: aboveBaseline,
                        borderColor: '{colors["success"]}',
                        backgroundColor: 'rgba(5, 150, 105, 0.1)',
                        borderWidth: this.currentView === 'monthly' ? 1.5 : 2.5,
                        tension: 0,
                        pointRadius: this.currentView === 'annual' ? 3 : 0,
                        pointHoverRadius: this.currentView === 'annual' ? 5 : 4,
                        pointBackgroundColor: '{colors["success"]}',
                        fill: 'origin',
                        spanGaps: false
                    }},
                    {{
                        label: `${{baseLabel}} (Below Baseline)`,
                        data: belowBaseline,
                        borderColor: '{colors["warning"]}',
                        backgroundColor: 'rgba(220, 38, 38, 0.1)',
                        borderWidth: this.currentView === 'monthly' ? 1.5 : 2.5,
                        tension: 0,
                        pointRadius: this.currentView === 'annual' ? 3 : 0,
                        pointHoverRadius: this.currentView === 'annual' ? 5 : 4,
                        pointBackgroundColor: '{colors["warning"]}',
                        fill: 'origin',
                        spanGaps: false
                    }}
                ];
            }}
            
            // ================================================================
            // 5. DATASET CREATION - CLIMATOLOGY
            // ================================================================
            
            createClimatologyDatasets() {{
                /**
                 * Create datasets for climatology view:
                 * - Historical percentile ranges (shaded bands)
                 * - Historical median line
                 * - Recent years overlay
                 */
                const days = Array.from({{length: 366}}, (_, i) => i + 1);
                
                const getValue = (dict, day) => dict && dict[day] !== undefined ? dict[day] : null;
                
                // Build arrays for each statistic
                const min = days.map(d => getValue(VIZ_DATA.climatology.min, d));
                const max = days.map(d => getValue(VIZ_DATA.climatology.max, d));
                const p5 = days.map(d => getValue(VIZ_DATA.climatology.p5, d));
                const p95 = days.map(d => getValue(VIZ_DATA.climatology.p95, d));
                const p25 = days.map(d => getValue(VIZ_DATA.climatology.p25, d));
                const p75 = days.map(d => getValue(VIZ_DATA.climatology.p75, d));
                const median = days.map(d => getValue(VIZ_DATA.climatology.median, d));

                const datasets = [];

                // --- Recent Years (Solid Lines) ---
                const currentYear = new Date().getFullYear();
                const yearConfigs = [
                    {{key: 'year_before_last', color: '#fbbf24', width: 2.5}},  // Yellow
                    {{key: 'last_year', color: '#ef4444', width: 2.5}},         // Red
                    {{key: 'this_year', color: '#3b82f6', width: 3}}           // Blue
                ];
                
                yearConfigs.forEach((config) => {{
                    const yearMap = {{
                        this_year: currentYear, 
                        last_year: currentYear-1, 
                        year_before_last: currentYear-2
                    }};
                    const yearStr = yearMap[config.key].toString();
                    const yearData = VIZ_DATA.yearly_doy[yearStr];
                    
                    if (yearData) {{
                        const label = yearMap[config.key].toString();
                        let values = days.map(d => getValue(yearData, d));
                        
                        // Only show current year up to today
                        if (config.key === 'this_year') {{
                            const todayDOY = Math.floor((new Date() - new Date(new Date().getFullYear(), 0, 0)) / 1000 / 86400);
                            for (let i = todayDOY; i < values.length; i++) values[i] = null;
                        }}
                        
                        datasets.push({{
                            label: label,
                            data: days.map((d, i) => ({{x: d, y: values[i]}})),
                            borderColor: config.color,
                            backgroundColor: config.color,
                            borderWidth: config.width,
                            pointRadius: 0,
                            fill: false,
                            tension: 0.2
                        }});
                    }}
                }});
                
                // --- Historical Median (Green Line) ---
                datasets.push({{
                    label: 'Historical Median',
                    data: days.map((d, i) => ({{x: d, y: median[i]}})),
                    borderColor: 'rgba(34, 197, 94, 1)',
                    borderWidth: 2.5,
                    pointRadius: 0,
                    fill: false,
                    tension: 0.2
                }});

                // --- Min-Max Band (Lightest Gray) ---
                datasets.push({{
                    label: 'Historical Range (Min-Max)',
                    data: days.map((d, i) => ({{x: d, y: min[i]}})),
                    borderColor: 'rgba(200, 200, 200, 0.5)',
                    borderWidth: 1,
                    fill: false,
                    pointRadius: 0,
                    tension: 0.1
                }});
                datasets.push({{
                    data: days.map((d, i) => ({{x: d, y: max[i]}})),
                    borderColor: 'rgba(200, 200, 200, 0.5)',
                    borderWidth: 1,
                    fill: '-1',
                    label: '',
                    backgroundColor: 'rgba(200, 200, 200, 0.2)',
                    pointRadius: 0,
                    skipLegend: true,
                    tension: 0.1
                }});

                // --- P5-P95 Band (Medium Gray) ---
                datasets.push({{
                    label: '90% Range (5th-95th percentile)',
                    data: days.map((d, i) => ({{x: d, y: p5[i]}})),
                    borderColor: 'rgba(150, 150, 150, 0.5)',
                    borderWidth: 1,
                    borderDash: [3, 3],
                    fill: false,
                    pointRadius: 0,
                    tension: 0.1
                }});
                datasets.push({{
                    data: days.map((d, i) => ({{x: d, y: p95[i]}})),
                    borderColor: 'rgba(150, 150, 150, 0.5)',
                    borderWidth: 1,
                    borderDash: [3, 3],
                    fill: '-1',
                    label: '',
                    backgroundColor: 'rgba(160, 160, 160, 0.35)',
                    pointRadius: 0,
                    skipLegend: true,
                    tension: 0.1
                }});

                // --- P25-P75 Band (Darker Gray - Interquartile Range) ---
                datasets.push({{
                    label: 'Interquartile Range (25th-75th percentile)',
                    data: days.map((d, i) => ({{x: d, y: p25[i]}})),
                    borderColor: 'rgba(120, 120, 120, 0.6)',
                    borderWidth: 1,
                    fill: false,
                    pointRadius: 0,
                    tension: 0.1
                }});
                datasets.push({{
                    data: days.map((d, i) => ({{x: d, y: p75[i]}})),
                    borderColor: 'rgba(120, 120, 120, 0.6)',
                    borderWidth: 1,
                    fill: '-1',
                    label: '',
                    backgroundColor: 'rgba(130, 130, 130, 0.6)',
                    pointRadius: 0,
                    skipLegend: true,
                    tension: 0.1
                }});

                return datasets;
            }}
            
            // ================================================================
            // 6. TREND LINE CALCULATION
            // ================================================================
            
            calculateTrendLine(data, slope) {{
                /**
                 * Calculate trend line endpoints for annual view
                 */
                if (data.length < 2) return [];
                
                const firstYear = data[0].year;
                const lastYear = data[data.length - 1].year;
                const years = lastYear - firstYear;
                const firstValue = data[0].value;
                const startValue = firstValue;
                const endValue = firstValue + (slope * years);
                
                return [
                    {{ x: new Date(firstYear, 0, 1).getTime(), y: startValue }},
                    {{ x: new Date(lastYear, 0, 1).getTime(), y: endValue }}
                ];
            }}
            
            // ================================================================
            // 7. VIEW SWITCHING
            // ================================================================
            
            setView(view) {{
                /**
                 * Switch between different chart views
                 * Updates button states and triggers chart update
                 */
                this.currentView = view;
                
                // Update button states
                document.querySelectorAll('.view-controls .btn-sm').forEach(btn => {{
                    btn.classList.remove('active');
                    if (btn.getAttribute('data-view') === view) {{
                        btn.classList.add('active');
                    }}
                }});
                
                this.updateChart();
            }}
            
            // ================================================================
            // 8. CHART UPDATE
            // ================================================================
            
            updateChart() {{
                /**
                 * Update chart based on current view
                 * Recreates chart if switching to/from climatology
                 */
                let datasets = [];
                
                // Climatology requires different chart type
                if (this.currentView === 'climatology') {{
                    if (this.mainChart) {{
                        this.mainChart.destroy();
                    }}
                    this.createClimatologyChart();
                    return;
                }}
                
                // If switching from climatology, recreate time-based chart
                if (!this.mainChart || this.mainChart.options.scales.x.type === 'linear') {{
                    if (this.mainChart) {{
                        this.mainChart.destroy();
                    }}
                    this.createMainChart();
                }}
                
                // Build datasets based on view
                switch(this.currentView) {{
                    case 'monthly':
                        datasets = datasets.concat(this.createColoredDatasets(VIZ_DATA.monthly, 'Monthly Mean'));
                        break;
                        
                    case 'annual':
                        datasets = datasets.concat(this.createColoredDatasets(VIZ_DATA.annual, 'Annual Mean'));
                        
                        // Add trend line
                        if (ANALYSIS_DATA.annual.data.length > 0) {{
                            const trendLine = this.calculateTrendLine(
                                ANALYSIS_DATA.annual.data, 
                                ANALYSIS_DATA.annual.slope
                            );
                            datasets.push({{
                                label: `Annual Trend: ${{ANALYSIS_DATA.annual.slope > 0 ? '+' : ''}}${{ANALYSIS_DATA.annual.slope.toFixed(2)}} mm/yr`,
                                data: trendLine,
                                borderColor: ANALYSIS_DATA.annual.trend === 'increasing' ? '{colors["success"]}' : 
                                            ANALYSIS_DATA.annual.trend === 'decreasing' ? '{colors["warning"]}' : '{colors["gray_500"]}',
                                borderWidth: 2,
                                borderDash: [8, 4],
                                tension: 0,
                                pointRadius: 0,
                                fill: false,
                            }});
                        }}
                        break;
                        
                    case 'smooth':
                        // Background monthly data (faded)
                        datasets.push({{
                            label: 'Monthly Mean (Background)',
                            data: VIZ_DATA.monthly,
                            borderColor: 'rgba(8, 145, 178, 0.2)',
                            backgroundColor: 'transparent',
                            borderWidth: 1,
                            tension: 0,
                            pointRadius: 0,
                            pointHoverRadius: 0
                        }});
                        
                        // Smoothed data (prominent)
                        datasets = datasets.concat(this.createColoredDatasets(VIZ_DATA.monthly_smooth, '3-Month Rolling Average'));
                        datasets.forEach(dataset => {{
                            if (dataset.label.includes('3-Month Rolling Average')) {{
                                dataset.borderWidth = 2.5;
                                dataset.tension = 0.2;
                            }}
                        }});
                        break;
                }}
                
                this.mainChart.data.datasets = datasets;
                this.mainChart.update();
            }}
            
            // ================================================================
            // 9. UTILITY FUNCTIONS
            // ================================================================
            
            resetZoom() {{
                /**
                 * Reset chart zoom to original view
                 */
                if (this.mainChart) {{
                    if (this.mainChart.resetZoom) {{
                        this.mainChart.resetZoom();
                    }} else {{
                        // Fallback for climatology
                        if (this.currentView === 'climatology') {{
                            this.mainChart.options.scales.x.min = 1;
                            this.mainChart.options.scales.x.max = 366;
                        }} else {{
                            delete this.mainChart.options.scales.x.min;
                            delete this.mainChart.options.scales.x.max;
                        }}
                        this.mainChart.update();
                    }}
                }}
            }}
            
            exportChart() {{
                /**
                 * Export current chart as PNG image
                 */
                const link = document.createElement('a');
                link.download = `groundwater_chart_${{new Date().toISOString().split('T')[0]}}.png`;
                link.href = this.mainChart.toBase64Image();
                link.click();
            }}
        }}
        
        // ====================================================================
        // INITIALIZE DASHBOARD
        // ====================================================================
        const dashboard = new GroundwaterDashboard();
    """


# ============================================================================
# 15. MAIN DASHBOARD GENERATION
# ============================================================================

def generate_dashboard(analysis_results, viz_data):
    """
    Generate the complete HTML dashboard by assembling all components.
    
    This is the main orchestration function that:
    1. Calculates SDG indicator
    2. Calls all HTML generation functions
    3. Assembles the complete HTML document
    4. Embeds data and JavaScript
    
    Parameters:
    -----------
    analysis_results : dict
        Complete analysis results from perform_streamlined_analysis()
    viz_data : dict
        Visualization data from prepare_visualization_data()
    
    Returns:
    --------
    str
        Complete HTML document as a single string
    
    Notes:
    ------
    - Generates a self-contained HTML file (no external dependencies except CDN)
    - Embeds all data as JSON in the HTML
    - Includes all CSS and JavaScript inline
    - Ready for immediate deployment to any web server or GitHub Pages
    """
    print("=" * 80)
    print("GENERATING HTML DASHBOARD")
    print("=" * 80)
    
    # --- Calculate SDG Indicator ---
    sdg_indicator = calculate_sdg_indicator(analysis_results)
    print(f"✓ SDG indicator calculated")
    
    # --- Generate HTML Sections ---
    header_html = create_header_section(analysis_results)
    print(f"✓ Header section generated")
    
    main_charts_html = create_main_charts_section(sdg_indicator, analysis_results)
    print(f"✓ Main charts section generated")
    
    statistics_html = create_statistics_section(analysis_results)
    print(f"✓ Statistics section generated")
    
    info_panels_html = create_info_panels_section(analysis_results)
    print(f"✓ Info panels generated")
    
    footer_html = create_footer_section()
    print(f"✓ Footer generated")
    
    # --- Generate Styles and JavaScript ---
    styles = get_dashboard_styles()
    print(f"✓ CSS styles generated")
    
    javascript = get_dashboard_javascript(sdg_indicator)
    print(f"✓ JavaScript generated")
    
    # --- Assemble Complete HTML Document ---
    html_template = create_html_template(
        analysis_results=analysis_results,
        viz_data=viz_data,
        sdg_indicator=sdg_indicator,
        header_html=header_html,
        main_charts_html=main_charts_html,
        statistics_html=statistics_html,
        info_panels_html=info_panels_html,
        footer_html=footer_html,
        styles=styles,
        javascript=javascript
    )
    print(f"✓ Complete HTML document assembled")
    print()
    
    return html_template


def create_html_template(analysis_results, viz_data, sdg_indicator, header_html, 
                         main_charts_html, statistics_html, info_panels_html, 
                         footer_html, styles, javascript):
    """
    Create the complete HTML document structure.
    
    Assembles all components into a single, self-contained HTML file with:
    - DOCTYPE and meta tags
    - CDN links for Chart.js libraries
    - Google Fonts
    - All CSS styles inline
    - All HTML content sections
    - Embedded JSON data
    - All JavaScript inline
    
    Parameters:
    -----------
    analysis_results : dict
        Complete analysis results
    viz_data : dict
        Visualization data
    sdg_indicator : dict
        SDG indicator
    header_html : str
        Header section HTML
    main_charts_html : str
        Main charts section HTML
    statistics_html : str
        Statistics section HTML
    info_panels_html : str
        Info panels HTML
    footer_html : str
        Footer HTML
    styles : str
        Complete CSS styles
    javascript : str
        Complete JavaScript code
    
    Returns:
    --------
    str
        Complete HTML document
    """
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="description" content="Finland National Groundwater Resources Dashboard - WSFS-O Model Analysis">
    <meta name="keywords" content="groundwater, Finland, WSFS-O, hydrology, trend analysis, Mann-Kendall, SDG 6.6.1">
    <meta name="author" content="WSFS-O Model Team">
    
    <title>Finland Groundwater Resources - WSFS-O Model Dashboard</title>
    
    <!-- Chart.js and Dependencies from CDN -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns@3"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2.0.1/dist/chartjs-plugin-zoom.min.js"></script>
    
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    
    <!-- Inline Styles -->
    {styles}
</head>
<body>
    <!-- ================================================================ -->
    <!-- HEADER SECTION                                                  -->
    <!-- ================================================================ -->
    {header_html}
    
    <!-- ================================================================ -->
    <!-- MAIN CONTENT CONTAINER                                          -->
    <!-- ================================================================ -->
    <div class="container">
        <!-- Main Charts Section -->
        {main_charts_html}
        
        <!-- Statistics Section -->
        {statistics_html}
        
        <!-- Info Panels Section -->
        {info_panels_html}
    </div>
    
    <!-- ================================================================ -->
    <!-- FOOTER SECTION                                                  -->
    <!-- ================================================================ -->
    {footer_html}
    
    <!-- ================================================================ -->
    <!-- EMBEDDED DATA AND JAVASCRIPT                                    -->
    <!-- ================================================================ -->
    <script>
        // ================================================================
        // EMBEDDED DATA
        // ================================================================
        // Analysis results and visualization data are embedded as JSON
        // This makes the dashboard completely self-contained
        
        const ANALYSIS_DATA = {json.dumps(analysis_results, indent=2)};
        const VIZ_DATA = {json.dumps(viz_data, indent=2)};
        
        // ================================================================
        // DASHBOARD JAVASCRIPT
        // ================================================================
        {javascript}
    </script>
</body>
</html>"""


# ============================================================================
# 16. MAIN EXECUTION FUNCTION
# ============================================================================

def main():
    """
    Main execution function - orchestrates the entire dashboard generation process.
    
    This function:
    1. Loads configuration and determines file paths
    2. Loads and prepares groundwater data
    3. Performs statistical analysis
    4. Prepares visualization data
    5. Generates HTML dashboard
    6. Saves dashboard to output file
    
    The function includes comprehensive error handling and progress reporting.
    
    Raises:
    -------
    FileNotFoundError
        If the input CSV file is not found
    pd.errors.EmptyDataError
        If the CSV file is empty
    Exception
        For any unexpected errors during processing
    
    Notes:
    ------
    - Uses shared.config for input/output paths
    - Creates output directory if it doesn't exist
    - Prints progress messages throughout execution
    - Generates dashboard with timestamp in filename
    """
    print()
    print("=" * 80)
    print("FINLAND GROUNDWATER RESOURCES DASHBOARD GENERATOR")
    print("=" * 80)
    print(f"Version: 2.0")
    print(f"Model: {DashboardConfig.MODEL_NAME}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print()

    try:
        # ====================================================================
        # STEP 1: CONFIGURE PATHS
        # ====================================================================
        print("STEP 1: Configuring paths...")
        
        wsfs_input_dir = get_input("wsfs_simulations_dir")
        wsfs_output_dir = get_output("wsfs_simulations_dir")
        
        # Ensure output directory exists
        wsfs_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Define input and output file paths
        csv_file_path = wsfs_input_dir / "wsfs_total_gw_storage_mm_fi.csv"
        output_file = wsfs_output_dir / "finland_wsfs_total_gw_storage_dashboard_2.html"
        
        print(f"✓ Input file: {csv_file_path}")
        print(f"✓ Output file: {output_file}")
        print()
        
        # ====================================================================
        # STEP 2: LOAD AND PREPARE DATA
        # ====================================================================
        print("STEP 2: Loading and preparing data...")
        df = load_and_prepare_data(str(csv_file_path))
        
        # ====================================================================
        # STEP 3: PERFORM STATISTICAL ANALYSIS
        # ====================================================================
        print("STEP 3: Performing statistical analysis...")
        analysis_results = perform_streamlined_analysis(df)
        
        # ====================================================================
        # STEP 4: PREPARE VISUALIZATION DATA
        # ====================================================================
        print("STEP 4: Preparing visualization data...")
        viz_data = prepare_visualization_data(df)
        
        # ====================================================================
        # STEP 5: GENERATE HTML DASHBOARD
        # ====================================================================
        print("STEP 5: Generating HTML dashboard...")
        html_dashboard = generate_dashboard(analysis_results, viz_data)
        
        # ====================================================================
        # STEP 6: SAVE DASHBOARD TO FILE
        # ====================================================================
        print("STEP 6: Saving dashboard to file...")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_dashboard)
        
        file_size_kb = output_file.stat().st_size / 1024
        print(f"✓ Dashboard saved: {output_file}")
        print(f"✓ File size: {file_size_kb:.1f} KB")
        print()
        
        # ====================================================================
        # SUCCESS SUMMARY
        # ====================================================================
        print("=" * 80)
        print("✅ DASHBOARD GENERATION COMPLETE!")
        print("=" * 80)
        print(f"Dashboard successfully generated and saved to:")
        print(f"  {output_file}")
        print()
        print(f"You can now:")
        print(f"  1. Open the HTML file in any web browser")
        print(f"  2. Deploy to GitHub Pages or geo-hub")
        print(f"  3. Share the file directly (fully self-contained)")
        print()
        print(f"Dashboard Features:")
        print(f"  • Interactive charts with 4 view modes")
        print(f"  • Zoom and pan functionality")
        print(f"  • Statistical trend analysis")
        print(f"  • SDG 6.6.1 indicator")
        print(f"  • Responsive design (mobile-friendly)")
        print(f"  • Export chart as PNG")
        print()
        print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        print()

    except FileNotFoundError:
        print()
        print("=" * 80)
        print("❌ ERROR: FILE NOT FOUND")
        print("=" * 80)
        print(f"The file '{csv_file_path}' was not found.")
        print(f"Please check:")
        print(f"  1. File path is correct")
        print(f"  2. File exists in the expected location")
        print(f"  3. File permissions allow reading")
        print("=" * 80)
        print()
        
    except pd.errors.EmptyDataError:
        print()
        print("=" * 80)
        print("❌ ERROR: EMPTY DATA FILE")
        print("=" * 80)
        print(f"The file '{csv_file_path}' is empty.")
        print(f"Please check:")
        print(f"  1. File contains data")
        print(f"  2. File format is correct (CSV)")
        print(f"  3. File has not been corrupted")
        print("=" * 80)
        print()
        
    except Exception as e:
        print()
        print("=" * 80)
        print("❌ ERROR: UNEXPECTED ERROR")
        print("=" * 80)
        print(f"An unexpected error occurred:")
        print(f"  {str(e)}")
        print()
        print(f"Error type: {type(e).__name__}")
        print()
        print("Please check:")
        print("  1. Input data format is correct")
        print("  2. All dependencies are installed")
        print("  3. Sufficient disk space for output")
        print("=" * 80)
        print()
        raise  # Re-raise to see full traceback if needed


# ============================================================================
# 17. SCRIPT ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    """
    Script entry point.
    
    This ensures the main() function is only called when the script
    is run directly (not when imported as a module).
    """
    main()
