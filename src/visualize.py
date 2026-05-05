import folium
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from folium.plugins import HeatMap


RISK_COLORS = {"High": "#d73027", "Medium": "#fee08b", "Low": "#1a9850"}


def plot_grid_map(gdf, output_path):
    center = [gdf["latitude"].mean(), gdf["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=6, tiles="CartoDB dark_matter")

    heat_data = [
        [row["latitude"], row["longitude"], row["failure_probability"]]
        for _, row in gdf[gdf["risk_level"] == "High"].iterrows()
    ]
    if heat_data:
        HeatMap(heat_data, radius=15, blur=12, name="High Risk Zones").add_to(m)

    for _, row in gdf.sample(min(800, len(gdf))).iterrows():
        color = RISK_COLORS.get(str(row.get("risk_level", "Low")), "#ccc")
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4, color=color, fill=True, fill_opacity=0.7,
            popup=folium.Popup(
                f"<b>Asset:</b> {row['asset_id']}<br>"
                f"<b>Type:</b> {row['asset_type']}<br>"
                f"<b>DisCo:</b> {row['disco']}<br>"
                f"<b>Failure Prob:</b> {row['failure_probability']:.2%}<br>"
                f"<b>Risk:</b> {row['risk_level']}<br>"
                f"<b>Population Served:</b> {row['population_served']:,}",
                max_width=250
            )
        ).add_to(m)

    folium.LayerControl().add_to(m)
    m.save(output_path)
    print(f"Grid failure map saved: {output_path}")


def plot_risk_distribution(df, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    risk_counts = df["risk_level"].value_counts()
    colors = [RISK_COLORS.get(str(k), "#ccc") for k in risk_counts.index]
    axes[0].pie(risk_counts.values, labels=risk_counts.index, colors=colors, autopct="%1.1f%%")
    axes[0].set_title("Asset Risk Level Distribution")

    disco_risk = df.groupby("disco")["failure_probability"].mean().sort_values(ascending=False)
    disco_risk.plot(kind="barh", color="#d73027", ax=axes[1])
    axes[1].set_title("Average Failure Probability by DisCo")
    axes[1].set_xlabel("Mean Failure Probability")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_feature_importance(fi_df, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fi_df, x="importance", y="feature", palette="RdYlGn_r", ax=ax)
    ax.set_title("Feature Importance — Grid Failure Prediction")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
