"""
Unified predictive maintenance system as a reusable Python module.

This is a cleaned library version of the original
`sources/unified_predictive_maintenance.py`, exposing the
`PredictiveMaintenanceSystem` class for programmatic use.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


class PredictiveMaintenanceSystem:
    """
    Comprehensive Predictive Maintenance System combining multiple approaches:
    - Failure curve analysis
    - RUL prediction
    - PCA-based anomaly detection
    - Health index computation
    """

    def __init__(self, rul_cap: int = 130) -> None:
        """
        Initialize the predictive maintenance system.

        Args:
            rul_cap: RUL capping value for training stability.
        """
        self.rul_cap = rul_cap
        self.scaler = StandardScaler()
        # Keep 95% of variance in PCA for health index and anomaly detection
        self.pca = PCA(n_components=0.95)
        self.rul_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.sensor_columns: List[str] = []
        self.operational_columns: List[str] = []

    # ------------------------------------------------------------------
    # Data loading and basic preprocessing
    # ------------------------------------------------------------------
    def load_cmapss_data(self, file_path: str | Path) -> pd.DataFrame:
        """
        Load C-MAPSS dataset (NASA Turbofan Engine Degradation Simulation Data).

        Args:
            file_path: Path to the dataset file.
        """
        file_path = str(file_path)
        column_names = ["unit", "cycle"] + [f"op_{i}" for i in range(1, 4)] + [
            f"sensor_{i}" for i in range(1, 22)
        ]

        df = pd.read_csv(file_path, sep=r"\s+", header=None)
        df.dropna(axis=1, inplace=True)
        df.columns = column_names[: df.shape[1]]

        self.sensor_columns = [c for c in df.columns if c.startswith("sensor_")]
        self.operational_columns = [c for c in df.columns if c.startswith("op_")]

        return df

    def compute_rul(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute Remaining Useful Life (RUL) for each record and a capped target.
        """
        max_cycles = df.groupby("unit")["cycle"].max().reset_index()
        max_cycles.columns = ["unit", "max_cycle"]

        df = df.merge(max_cycles, on="unit")
        df["RUL"] = df["max_cycle"] - df["cycle"]
        df["RUL_capped"] = np.minimum(df["RUL"], self.rul_cap)
        return df

    def preprocess_data(self, df: pd.DataFrame, drop_cols: Optional[Iterable[str]] = None) -> pd.DataFrame:
        """
        Basic preprocessing: optional column dropping and removal of constant sensors.
        """
        df_processed = df.copy()

        if drop_cols:
            df_processed = df_processed.drop(columns=list(drop_cols), errors="ignore")

        constant_cols: List[str] = []
        for col in self.sensor_columns:
            if col in df_processed.columns and df_processed[col].std() == 0:
                constant_cols.append(col)

        if constant_cols:
            df_processed = df_processed.drop(columns=constant_cols)

        return df_processed

    # ------------------------------------------------------------------
    # PCA-based health index and anomaly detection
    # ------------------------------------------------------------------
    def compute_health_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute a PCA-based health index on sensor data.
        """
        sensor_data = df[self.sensor_columns].fillna(0.0)
        sensor_scaled = self.scaler.fit_transform(sensor_data)

        pca_components = self.pca.fit_transform(sensor_scaled)
        weights = self.pca.explained_variance_ratio_[:3]
        health_index = np.dot(pca_components[:, :3], weights)

        # Normalize to [0, 1] for interpretability
        health_index = (health_index - health_index.min()) / (health_index.max() - health_index.min())
        df = df.copy()
        df["health_index"] = health_index
        return df

    def detect_anomalies_pca(self, df: pd.DataFrame, threshold_percentile: float = 95.0) -> pd.DataFrame:
        """
        Detect anomalies using PCA reconstruction error.
        """
        sensor_data = df[self.sensor_columns].fillna(0.0)
        sensor_scaled = self.scaler.transform(sensor_data)
        pca_transformed = self.pca.transform(sensor_scaled)

        reconstructed = self.pca.inverse_transform(pca_transformed)
        reconstruction_error = np.mean((sensor_scaled - reconstructed) ** 2, axis=1)

        threshold = np.percentile(reconstruction_error, threshold_percentile)

        df = df.copy()
        df["anomaly"] = reconstruction_error > threshold
        df["reconstruction_error"] = reconstruction_error
        return df

    # ------------------------------------------------------------------
    # Failure curves and RUL model
    # ------------------------------------------------------------------
    def analyze_failure_curves(self, df: pd.DataFrame, max_units: int = 5) -> None:
        """
        Produce a small set of exploratory plots for RUL, health index, and anomalies.
        """
        plt.figure(figsize=(12, 8))

        # 1) RUL distribution
        ax1 = plt.subplot(2, 2, 1)
        ax1.hist(df["RUL"], bins=50, alpha=0.7, edgecolor="black")
        ax1.set_title("RUL distribution")

        # 2) Health index vs RUL
        ax2 = plt.subplot(2, 2, 2)
        ax2.scatter(df["RUL"], df["health_index"], alpha=0.3)
        ax2.set_title("Health index vs RUL")

        # 3) Sample failure curves
        ax3 = plt.subplot(2, 2, 3)
        for unit in df["unit"].unique()[:max_units]:
            unit_data = df[df["unit"] == unit].sort_values("cycle")
            ax3.plot(unit_data["cycle"], unit_data["RUL"], label=f"Engine {unit}")
        ax3.set_title("Sample failure curves")
        ax3.legend(fontsize=8)

        # 4) Anomaly rate vs RUL
        ax4 = plt.subplot(2, 2, 4)
        anomaly_by_rul = df.groupby("RUL")["anomaly"].mean()
        ax4.plot(anomaly_by_rul.index, anomaly_by_rul.values)
        ax4.set_title("Anomaly rate vs RUL")

        plt.tight_layout()
        plt.show()

    def train_rul_model(self, df: pd.DataFrame) -> dict:
        """
        Train a RUL regression model on sensors + ops + health index.
        """
        feature_cols = self.sensor_columns + self.operational_columns + ["health_index"]
        feature_cols = [c for c in feature_cols if c in df.columns]

        X = df[feature_cols].fillna(0.0)
        y = df["RUL_capped"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        self.rul_model.fit(X_train, y_train)

        y_pred_train = self.rul_model.predict(X_train)
        y_pred_test = self.rul_model.predict(X_test)

        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_pred_train)))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
        train_mae = float(mean_absolute_error(y_train, y_pred_train))
        test_mae = float(mean_absolute_error(y_test, y_pred_test))

        results = {
            "train_rmse": train_rmse,
            "test_rmse": test_rmse,
            "train_mae": train_mae,
            "test_mae": test_mae,
            "feature_importance": dict(zip(feature_cols, self.rul_model.feature_importances_)),
        }
        return results

    def predict_rul(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict RUL for new data.
        """
        feature_cols = self.sensor_columns + self.operational_columns + ["health_index"]
        feature_cols = [c for c in feature_cols if c in df.columns]
        X = df[feature_cols].fillna(0.0)
        return self.rul_model.predict(X)

    # ------------------------------------------------------------------
    # Alerting
    # ------------------------------------------------------------------
    def generate_maintenance_alerts(
        self,
        df: pd.DataFrame,
        rul_threshold: float = 30.0,
        anomaly_threshold: float = 0.8,
    ) -> pd.DataFrame:
        """
        Generate simple maintenance alerts based on RUL and anomaly score.
        """
        df = df.copy()
        df["rul_alert"] = df["RUL"] <= rul_threshold
        df["anomaly_alert"] = df["reconstruction_error"] > anomaly_threshold
        df["maintenance_alert"] = df["rul_alert"] | df["anomaly_alert"]

        conditions = [
            (df["RUL"] <= 10) | (df["reconstruction_error"] > 1.0),
            (df["RUL"] <= 20) | (df["reconstruction_error"] > 0.8),
            (df["RUL"] <= 30) | (df["reconstruction_error"] > 0.6),
        ]
        choices = ["Critical", "High", "Medium"]
        df["alert_priority"] = np.select(conditions, choices, default="Low")
        return df

    # ------------------------------------------------------------------
    # End-to-end helper
    # ------------------------------------------------------------------
    def run_complete_pipeline(
        self,
        file_path: str | Path,
        drop_cols: Optional[Iterable[str]] = None,
        analyze: bool = False,
    ) -> pd.DataFrame:
        """
        Run the complete predictive maintenance pipeline on a CMAPSS file.

        This is a convenience wrapper; for more control, call the individual
        methods (load_cmapss_data, compute_rul, compute_health_index, etc.).
        """
        df = self.load_cmapss_data(file_path)
        df = self.compute_rul(df)
        df = self.preprocess_data(df, drop_cols)
        df = self.compute_health_index(df)
        df = self.detect_anomalies_pca(df)
        _ = self.train_rul_model(df)
        df = df.copy()
        df["RUL_predicted"] = self.predict_rul(df)
        df = self.generate_maintenance_alerts(df)

        if analyze:
            self.analyze_failure_curves(df)

        return df


__all__ = ["PredictiveMaintenanceSystem"]


