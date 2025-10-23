import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from scipy import stats

class FeatureEngineer:
    """
    Advanced feature engineering for yield prediction using vegetation indices,
    soil properties, and rainfall trends.
    """

    def __init__(self):
        self.poly_features = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)

    def calculate_vegetation_indices(self, df):
        """
        Calculate vegetation indices from Sentinel-2 multispectral bands.
        """
        if all(col in df.columns for col in ['s2_b4_red', 's2_b8_nir', 's2_b2_blue', 's2_b3_green']):
            # NDVI (Normalized Difference Vegetation Index)
            df['ndvi'] = (df['s2_b8_nir'] - df['s2_b4_red']) / (df['s2_b8_nir'] + df['s2_b4_red'] + 1e-10)

            # EVI (Enhanced Vegetation Index) - uses blue band for atmospheric correction
            df['evi'] = 2.5 * (df['s2_b8_nir'] - df['s2_b4_red']) / (df['s2_b8_nir'] + 6 * df['s2_b4_red'] - 7.5 * df['s2_b2_blue'] + 1)

            # SAVI (Soil Adjusted Vegetation Index) - reduces soil brightness effects
            L = 0.5  # Soil brightness correction factor for most vegetation types
            df['savi'] = ((df['s2_b8_nir'] - df['s2_b4_red']) / (df['s2_b8_nir'] + df['s2_b4_red'] + L)) * (1 + L)

            # ARVI (Atmospherically Resistant Vegetation Index) - reduces atmospheric effects
            df['arvi'] = (df['s2_b8_nir'] - (2 * df['s2_b4_red'] - df['s2_b2_blue'])) / (df['s2_b8_nir'] + (2 * df['s2_b4_red'] - df['s2_b2_blue']) + 1e-10)

            # GNDVI (Green Normalized Difference Vegetation Index) - sensitive to chlorophyll
            df['gndvi'] = (df['s2_b8_nir'] - df['s2_b3_green']) / (df['s2_b8_nir'] + df['s2_b3_green'] + 1e-10)

            # NDRE (Normalized Difference Red Edge) - approximation using available bands
            # Using NIR and red as proxy for red edge vegetation index
            df['ndre_proxy'] = (df['s2_b8_nir'] - df['s2_b4_red']) / (df['s2_b8_nir'] + df['s2_b4_red'] + 1e-10)

        return df

    def calculate_rainfall_trends(self, df):
        """
        Calculate rainfall trends and patterns from weather data.
        """
        if 'precipitation_mm' in df.columns:
            # Cumulative precipitation over growing season
            df['precipitation_cumulative'] = df.groupby('plot_id')['precipitation_mm'].cumsum()

            # Weekly precipitation categories
            df['precipitation_category'] = pd.cut(df['precipitation_mm'],
                                                bins=[0, 5, 15, 30, np.inf],
                                                labels=['very_dry', 'dry', 'moderate', 'heavy'])

            # Drought stress indicator (consecutive dry weeks)
            df['is_dry_week'] = df['precipitation_mm'] < 5  # Less than 5mm considered dry
            df['dry_spell_length'] = df.groupby('plot_id')['is_dry_week'].rolling(4, min_periods=1).sum().reset_index(0, drop=True)

            # Precipitation intensity variation
            df['precipitation_intensity'] = df['precipitation_mm'] / 7  # mm/day equivalent

            # Water balance approximation
            # Simplified: precipitation minus estimated evapotranspiration
            estimated_et = df['temp_avg_c'] * 0.1 + df['solar_radiation_mj_m2'] * 0.05  # Rough ET estimate
            df['water_balance'] = df['precipitation_mm'] - estimated_et

        return df

    def calculate_soil_features(self, df):
        """
        Calculate soil-related features and interactions from IoT sensor data.
        """
        if all(col in df.columns for col in ['iot_soil_moisture_pct', 'iot_soil_temp_c', 'iot_soil_ec_ds_m']):
            # Soil moisture stress indicators
            df['soil_moisture_stress'] = np.where(df['iot_soil_moisture_pct'] < 20, 2,  # Severe stress
                                                np.where(df['iot_soil_moisture_pct'] < 30, 1,  # Moderate stress
                                                       np.where(df['iot_soil_moisture_pct'] > 60, -1, 0)))  # Optimal/wet

            # Soil temperature suitability (optimal range for most crops: 15-30°C)
            df['soil_temp_suitability'] = 1 - abs(df['iot_soil_temp_c'] - 22.5) / 22.5

            # Soil electrical conductivity (salinity stress indicator)
            # Optimal EC range: 0.5-2.5 dS/m for most crops
            df['soil_salinity_stress'] = np.where(df['iot_soil_ec_ds_m'] > 4, 2,  # High salinity
                                                np.where(df['iot_soil_ec_ds_m'] > 2.5, 1, 0))  # Moderate salinity

            # Soil moisture-temperature interaction
            df['soil_moisture_temp_interaction'] = df['iot_soil_moisture_pct'] * df['iot_soil_temp_c'] / 100

        # Soil type encoding (if available)
        if 'soil_type' in df.columns:
            soil_dummies = pd.get_dummies(df['soil_type'], prefix='soil_type')
            df = pd.concat([df, soil_dummies], axis=1)

        return df

    def calculate_temporal_features(self, df):
        """
        Calculate temporal patterns and trends for weekly data.
        """
        # Seasonal decomposition features
        df['temp_anomaly'] = df['temp_avg_c'] - df.groupby('week')['temp_avg_c'].transform('mean')

        # Growth stage indicators based on week
        df['is_early_season'] = df['week'].isin(range(1, 7))      # Weeks 1-6: Establishment
        df['is_mid_season'] = df['week'].isin(range(7, 16))       # Weeks 7-15: Vegetative growth
        df['is_late_season'] = df['week'].isin(range(16, 25))     # Weeks 16-24: Reproductive/maturity

        # Vegetation health trends (using NDVI)
        if 'ndvi' in df.columns:
            df['ndvi_trend'] = df.groupby('plot_id')['ndvi'].pct_change(periods=1)
            df['ndvi_momentum'] = df.groupby('plot_id')['ndvi_trend'].rolling(2, min_periods=1).mean().reset_index(0, drop=True)

        # Temperature stress indicators
        df['heat_stress'] = np.where(df['temp_max_c'] > 35, 2,
                                   np.where(df['temp_max_c'] > 30, 1, 0))
        df['cold_stress'] = np.where(df['temp_min_c'] < 10, 2,
                                   np.where(df['temp_min_c'] < 15, 1, 0))

        # Solar radiation trends
        if 'solar_radiation_mj_m2' in df.columns:
            df['radiation_trend'] = df.groupby('plot_id')['solar_radiation_mj_m2'].pct_change(periods=1)

        return df

    def calculate_sar_features(self, df):
        """
        Calculate SAR (Sentinel-1) derived features from backscatter data.
        """
        if all(col in df.columns for col in ['s1_vv_sigma0', 's1_vh_sigma0']):
            # SAR backscatter ratios
            df['sar_vh_vv_ratio'] = df['s1_vh_sigma0'] / (df['s1_vv_sigma0'] + 1e-10)

            # SAR polarization difference
            df['sar_polarization_diff'] = df['s1_vh_sigma0'] - df['s1_vv_sigma0']

            # SAR mean backscatter
            df['sar_mean_backscatter'] = (df['s1_vv_sigma0'] + df['s1_vh_sigma0']) / 2

            # SAR backscatter variance (simplified texture measure)
            df['sar_backscatter_variance'] = ((df['s1_vv_sigma0'] - df['sar_mean_backscatter'])**2 +
                                            (df['s1_vh_sigma0'] - df['sar_mean_backscatter'])**2) / 2

            # Cross-polarization ratio (VH/VV) - sensitive to vegetation structure
            df['sar_crosspol_ratio'] = df['s1_vh_sigma0'] / (df['s1_vv_sigma0'] + 1e-10)

            # Radar vegetation index approximation
            # RVI = 4 * VH / (VV + VH) - simplified version
            df['sar_rvi'] = 4 * df['s1_vh_sigma0'] / (df['s1_vv_sigma0'] + df['s1_vh_sigma0'] + 1e-10)

        return df

    def create_polynomial_features(self, df, feature_cols):
        """
        Create polynomial interaction features (skip if NaN values present).
        """
        # Select key features for polynomial expansion
        key_features = ['ndvi', 'precipitation_mm', 'temp_avg_c', 'iot_soil_moisture_pct']
        available_features = [f for f in key_features if f in df.columns]

        if available_features and not df[available_features].isnull().any().any():
            try:
                poly_matrix = self.poly_features.fit_transform(df[available_features])
                poly_feature_names = self.poly_features.get_feature_names_out(available_features)

                # Add polynomial features to dataframe
                poly_df = pd.DataFrame(poly_matrix, columns=poly_feature_names, index=df.index)
                df = pd.concat([df, poly_df], axis=1)
            except ValueError:
                print("Skipping polynomial features due to NaN values or other issues")

        return df

    def calculate_statistical_features(self, df):
        """
        Calculate statistical features for robustness.
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        # Z-scores for outlier detection
        for col in numeric_cols:
            if col not in ['farm_id', 'month', 'yield_kg_ha']:  # Exclude ID and target columns
                df[f'{col}_zscore'] = stats.zscore(df[col], nan_policy='omit')

        # Rolling statistics for temporal patterns (4-week windows)
        rolling_features = ['ndvi', 'precipitation_mm', 'temp_avg_c', 'iot_soil_moisture_pct']
        for col in rolling_features:
            if col in df.columns:
                # 4-week rolling statistics
                df[f'{col}_rolling_mean_4w'] = df.groupby('plot_id')[col].rolling(4, min_periods=1).mean().reset_index(0, drop=True)
                df[f'{col}_rolling_std_4w'] = df.groupby('plot_id')[col].rolling(4, min_periods=1).std().reset_index(0, drop=True)
                df[f'{col}_rolling_max_4w'] = df.groupby('plot_id')[col].rolling(4, min_periods=1).max().reset_index(0, drop=True)

        return df

    def engineer_features(self, df):
        """
        Complete feature engineering pipeline.
        """
        print("Starting feature engineering...")

        # Calculate vegetation indices
        df = self.calculate_vegetation_indices(df)
        print("Vegetation indices calculated")

        # Calculate rainfall trends
        df = self.calculate_rainfall_trends(df)
        print("Rainfall trends calculated")

        # Calculate soil features
        df = self.calculate_soil_features(df)
        print("Soil features calculated")

        # Calculate temporal features
        df = self.calculate_temporal_features(df)
        print("Temporal features calculated")

        # Calculate SAR features
        df = self.calculate_sar_features(df)
        print("SAR features calculated")

        # Calculate statistical features
        df = self.calculate_statistical_features(df)
        print("Statistical features calculated")

        # Create polynomial features (selective)
        feature_cols = [col for col in df.columns if col not in ['farm_id', 'date', 'yield_kg_ha', 'soil_texture']]
        df = self.create_polynomial_features(df, feature_cols)
        print("Polynomial features created")

        print(f"Feature engineering complete. Final shape: {df.shape}")
        return df

if __name__ == "__main__":
    # Load realistic dataset
    df = pd.read_csv('realistic_sample_dataset.csv')

    # Apply feature engineering
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_features(df)

    # Save engineered features
    df_engineered.to_csv('realistic_engineered_features.csv', index=False)
    print(f"Realistic engineered features saved. Shape: {df_engineered.shape}")
    print(f"Number of features: {len(df_engineered.columns)}")
    print("\nFeature engineering complete with realistic Sentinel-2/1 data:")
    print("- Vegetation indices: NDVI, EVI, SAVI, ARVI, GNDVI")
    print("- SAR features: backscatter ratios, polarization differences, RVI")
    print("- Soil features: moisture/temperature stress, salinity indicators")
    print("- Weather features: precipitation trends, water balance, temperature stress")
    print("- Temporal features: growth stages, rolling statistics, vegetation trends")