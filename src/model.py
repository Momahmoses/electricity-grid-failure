import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib


FEATURES = [
    "transformer_age_years", "line_length_km", "load_factor", "voltage_kv",
    "fault_history_count", "vegetation_encroachment_m", "last_maintenance_days",
    "temperature_c", "humidity_pct", "wind_speed_kmh", "rainfall_mm",
    "lightning_index", "asset_type_code", "disco_code"
]
TARGET = "failed"


def train(df, config):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"],
        stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        learning_rate=config["model"]["learning_rate"],
        random_state=config["model"]["random_state"],
        eval_metric="logloss",
        use_label_encoder=False,
        n_jobs=-1
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }
    return model, metrics


def predict_risk(model, df, config):
    df = df.copy()
    probs = model.predict_proba(df[FEATURES])[:, 1]
    thresholds = config["failure_thresholds"]
    df["failure_probability"] = probs
    df["risk_level"] = pd.cut(
        probs,
        bins=[-np.inf, thresholds["medium_risk"], thresholds["high_risk"], np.inf],
        labels=["Low", "Medium", "High"]
    )
    return df


def generate_maintenance_schedule(df):
    high_risk = df[df["risk_level"] == "High"].sort_values(
        ["failure_probability", "population_served"], ascending=[False, False]
    )
    schedule = high_risk[["asset_id", "asset_type", "disco", "latitude", "longitude",
                           "failure_probability", "population_served", "last_maintenance_days"]].copy()
    schedule["maintenance_priority"] = range(1, len(schedule) + 1)
    schedule["recommended_action"] = schedule.apply(
        lambda r: "Replace transformer" if r["asset_type"] == "transformer" and r["last_maintenance_days"] > 365
        else "Vegetation clearance" if r["last_maintenance_days"] > 180
        else "Load balancing inspection",
        axis=1
    )
    return schedule


def save_model(model, path):
    joblib.dump(model, path)


def feature_importance(model):
    return pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
