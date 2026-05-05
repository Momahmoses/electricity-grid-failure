import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
import yaml


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def generate_grid_dataset(n_assets=4000, seed=42):
    np.random.seed(seed)
    discos = ["Eko DisCo", "Ikeja DisCo", "Abuja DisCo",
              "Ibadan DisCo", "Enugu DisCo", "Kano DisCo"]
    asset_types = ["transformer", "feeder_line", "substation", "distribution_pole"]

    data = {
        "asset_id": [f"ASSET_{i:05d}" for i in range(n_assets)],
        "asset_type": np.random.choice(asset_types, n_assets, p=[0.3, 0.4, 0.1, 0.2]),
        "disco": np.random.choice(discos, n_assets),
        "latitude": np.random.uniform(4.0, 13.5, n_assets),
        "longitude": np.random.uniform(3.0, 14.5, n_assets),
        "transformer_age_years": np.random.uniform(1, 40, n_assets),
        "line_length_km": np.random.exponential(scale=5, size=n_assets),
        "load_factor": np.random.uniform(0.3, 1.2, n_assets),
        "voltage_kv": np.random.choice([0.415, 11, 33, 132], n_assets, p=[0.4, 0.35, 0.2, 0.05]),
        "fault_history_count": np.random.poisson(lam=3, size=n_assets),
        "vegetation_encroachment_m": np.random.exponential(scale=2, size=n_assets),
        "last_maintenance_days": np.random.exponential(scale=180, size=n_assets),
        "temperature_c": np.random.normal(32, 5, n_assets),
        "humidity_pct": np.random.uniform(30, 95, n_assets),
        "wind_speed_kmh": np.random.exponential(scale=15, size=n_assets),
        "rainfall_mm": np.random.exponential(scale=20, size=n_assets),
        "lightning_index": np.random.uniform(0, 10, n_assets),
        "population_served": np.random.lognormal(mean=7, sigma=1.2, size=n_assets).astype(int),
    }
    df = pd.DataFrame(data)
    df["asset_type_code"] = pd.Categorical(df["asset_type"]).codes
    df["disco_code"] = pd.Categorical(df["disco"]).codes

    failure_score = (
        0.35 * df["transformer_age_years"] / 40
        + 0.25 * df["load_factor"]
        + 0.20 * df["fault_history_count"] / df["fault_history_count"].max()
        + 0.10 * df["vegetation_encroachment_m"] / df["vegetation_encroachment_m"].max()
        + 0.05 * df["last_maintenance_days"] / df["last_maintenance_days"].max()
        + 0.03 * df["lightning_index"] / 10
        + 0.02 * df["rainfall_mm"] / df["rainfall_mm"].max()
        + np.random.normal(0, 0.05, n_assets)
    )
    df["failed"] = (failure_score > failure_score.quantile(0.35)).astype(int)
    return df


def to_geodataframe(df):
    return gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326"
    )
