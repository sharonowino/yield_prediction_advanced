import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sample_dataset(n_plots=500, n_weeks=24):
    """
    Generate realistic synthetic dataset for smallholder farms with:
    - Sentinel-2 multispectral bands (B2, B3, B4, B8) at 10m resolution
    - Sentinel-1 SAR (VV, VH backscatter, orbit/incidence-angle normalized)
    - IoT sensors (soil moisture %, temperature °C, soil EC)
    - Weather API (daily precipitation, min/max temp, solar radiation)
    - Plot-level yields (t/ha) at season end
    - Weekly temporal resolution with realistic missing data patterns
    """
    np.random.seed(42)
    random.seed(42)

    # Base date for time series (growing season)
    start_date = datetime(2023, 3, 1)  # March start

    data = []

    for plot_id in range(n_plots):
        # Plot location (smallholder farms in fragmented landscape)
        lat = np.random.uniform(0.2, 0.8)   # Kakamega region
        lon = np.random.uniform(34.5, 35.2)

        # Plot characteristics
        plot_area_ha = np.random.uniform(0.1, 2.0)  # Smallholder plot sizes
        soil_type = np.random.choice(['clay', 'sandy_loam', 'loam', 'silt'], p=[0.25, 0.25, 0.25, 0.25])

        # Generate weekly data for growing season
        for week in range(n_weeks):
            date = start_date + timedelta(weeks=week)

            # Weather data (daily aggregates converted to weekly)
            # Seasonal patterns with realistic variability
            base_temp = 22 + 3 * np.sin(2 * np.pi * week / 24)  # Seasonal temperature variation
            min_temp = base_temp - np.random.uniform(2, 5)
            max_temp = base_temp + np.random.uniform(3, 8)
            avg_temp = (min_temp + max_temp) / 2

            # Precipitation with realistic patterns (more in rainy season)
            rainfall_intensity = 0.5 + 0.8 * np.exp(-(week - 12)**2 / 50)  # Peak around week 12
            precipitation_mm = np.random.exponential(15 * rainfall_intensity)

            # Solar radiation (MJ/m²/day)
            solar_radiation = 18 + 5 * np.sin(2 * np.pi * week / 24) + np.random.normal(0, 2)

            # Sentinel-2 multispectral bands (10m resolution)
            # Realistic reflectance values with seasonal vegetation growth
            vegetation_stage = min(1.0, week / 16.0)  # Growth curve peaking at week 16

            # Blue band (B2) - 490nm
            b2_reflectance = 0.05 + 0.02 * vegetation_stage + np.random.normal(0, 0.01)

            # Green band (B3) - 560nm
            b3_reflectance = 0.06 + 0.03 * vegetation_stage + np.random.normal(0, 0.01)

            # Red band (B4) - 665nm
            b4_reflectance = 0.04 + 0.08 * (1 - vegetation_stage) + np.random.normal(0, 0.01)  # Decreases with growth

            # NIR band (B8) - 842nm
            b8_reflectance = 0.25 + 0.20 * vegetation_stage + np.random.normal(0, 0.02)

            # Sentinel-1 SAR data (sigma0 backscatter, orbit/incidence-angle normalized)
            # VV and VH polarizations with realistic ranges
            incidence_angle = np.random.uniform(30, 45)  # Typical incidence angles

            # SAR backscatter influenced by soil moisture and vegetation
            soil_moisture_effect = np.random.uniform(0.2, 0.8)
            vegetation_effect = vegetation_stage

            # VV backscatter (sigma0)
            vv_sigma0 = -12 + 3 * soil_moisture_effect - 2 * vegetation_effect + np.random.normal(0, 1)

            # VH backscatter (sigma0)
            vh_sigma0 = -18 + 2 * soil_moisture_effect - 1.5 * vegetation_effect + np.random.normal(0, 0.8)

            # Missing data simulation (fragmented satellite coverage)
            # Clouds and revisit gaps create realistic missing patterns
            cloud_probability = 0.25 + 0.15 * np.sin(2 * np.pi * week / 4)  # Seasonal cloud patterns
            sar_missing_prob = 0.15  # SAR has better coverage than optical

            # Sentinel-2 availability (affected by clouds)
            s2_available = np.random.random() > cloud_probability
            if not s2_available:
                b2_reflectance = b3_reflectance = b4_reflectance = b8_reflectance = np.nan

            # Sentinel-1 availability (SAR less affected by weather)
            s1_available = np.random.random() > sar_missing_prob
            if not s1_available:
                vv_sigma0 = vh_sigma0 = np.nan

            # IoT sensor data
            # Soil moisture (%) - varies with rainfall and irrigation
            base_soil_moisture = 25 + 15 * soil_moisture_effect
            iot_soil_moisture = base_soil_moisture + 5 * (precipitation_mm / 20) + np.random.normal(0, 3)

            # Soil temperature (°C) - follows air temperature with lag
            iot_soil_temp = avg_temp + np.random.normal(0, 1)

            # Soil electrical conductivity (optional, dS/m)
            iot_soil_ec = np.random.uniform(0.5, 2.5) + 0.5 * soil_moisture_effect

            # Sensor failures (5-10% missing data)
            sensor_failure = np.random.random() < 0.08
            if sensor_failure:
                iot_soil_moisture = iot_soil_temp = iot_soil_ec = np.nan

            # Ground truth yield (t/ha) - only at season end (week 23)
            if week == 23:  # Final week of season
                # Yield influenced by cumulative factors throughout season
                yield_t_ha = (2.5 +  # Base yield
                            1.5 * vegetation_stage +  # Vegetation health
                            0.8 * soil_moisture_effect +  # Soil moisture
                            0.3 * (precipitation_mm / 10) -  # Rainfall benefit
                            0.2 * abs(avg_temp - 25))  # Temperature stress

                yield_t_ha += np.random.normal(0, 0.3)  # Random variation
                yield_t_ha = max(0.5, yield_t_ha)  # Minimum yield
            else:
                yield_t_ha = np.nan

            data.append({
                'plot_id': plot_id,
                'date': date,
                'latitude': lat,
                'longitude': lon,
                'week': week + 1,
                'plot_area_ha': plot_area_ha,
                'soil_type': soil_type,

                # Weather data
                'precipitation_mm': precipitation_mm,
                'temp_min_c': min_temp,
                'temp_max_c': max_temp,
                'temp_avg_c': avg_temp,
                'solar_radiation_mj_m2': solar_radiation,

                # Sentinel-2 multispectral (10m resolution)
                's2_b2_blue': b2_reflectance,
                's2_b3_green': b3_reflectance,
                's2_b4_red': b4_reflectance,
                's2_b8_nir': b8_reflectance,

                # Sentinel-1 SAR (sigma0, orbit/incidence normalized)
                's1_vv_sigma0': vv_sigma0,
                's1_vh_sigma0': vh_sigma0,
                's1_incidence_angle': incidence_angle,

                # IoT sensors
                'iot_soil_moisture_pct': iot_soil_moisture,
                'iot_soil_temp_c': iot_soil_temp,
                'iot_soil_ec_ds_m': iot_soil_ec,

                # Ground truth
                'yield_t_ha': yield_t_ha
            })

    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    # Generate realistic sample dataset
    df = generate_sample_dataset(n_plots=300, n_weeks=24)
    df.to_csv('realistic_sample_dataset.csv', index=False)
    print(f"Generated realistic dataset with {len(df)} records ({len(df)//24} plots × 24 weeks)")
    print("\nData sources included:")
    print("- Sentinel-2: B2, B3, B4, B8 bands (10m resolution)")
    print("- Sentinel-1: VV, VH backscatter (sigma0, orbit/incidence normalized)")
    print("- IoT sensors: soil moisture (%), temperature (°C), soil EC (dS/m)")
    print("- Weather API: precipitation (mm), min/max/avg temp (°C), solar radiation (MJ/m²)")
    print("- Ground truth: plot-level yields (t/ha) at season end")
    print("\nMissing data patterns:")
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            missing_pct = df[col].isnull().sum() / len(df) * 100
            if missing_pct > 0:
                print(".1f")
    print("\nTemporal resolution: Weekly features per plot")
    print(f"Total plots: {df['plot_id'].nunique()}")
    print(f"Weeks per season: {df['week'].max()}")
    print(f"Final yields recorded: {df['yield_t_ha'].notna().sum()} records")