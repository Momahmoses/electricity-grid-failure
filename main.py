import os
from src.data_loader import load_config, generate_grid_dataset, to_geodataframe
from src.model import train, predict_risk, generate_maintenance_schedule, save_model, feature_importance
from src.visualize import plot_grid_map, plot_risk_distribution, plot_feature_importance


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    config = load_config("config.yaml")
    print(f"[1/5] Config loaded — DisCos: {', '.join(config['discos'])}")

    df = generate_grid_dataset(n_assets=4000)
    print(f"[2/5] {len(df)} grid assets loaded — {df['failed'].sum()} historical failures")

    model, metrics = train(df, config)
    print(f"[3/5] Model trained — AUC: {metrics['roc_auc']:.4f}")
    print(metrics["classification_report"])
    save_model(model, "models/grid_failure_model.pkl")

    result_df = predict_risk(model, df, config)
    result_df.to_csv(config["output"]["prediction_report"], index=False)

    schedule = generate_maintenance_schedule(result_df)
    schedule.to_csv(config["output"]["maintenance_schedule"], index=False)
    high_count = (result_df["risk_level"] == "High").sum()
    print(f"[4/5] {high_count} high-risk assets — {len(schedule)} maintenance actions scheduled")

    fi_df = feature_importance(model)
    gdf = to_geodataframe(result_df)
    plot_grid_map(gdf, config["output"]["failure_map"])
    plot_risk_distribution(result_df, config["output"]["risk_chart"])
    plot_feature_importance(fi_df, "outputs/feature_importance.png")
    print("[5/5] All outputs saved to /outputs/")
    print("\nDone.")


if __name__ == "__main__":
    main()
