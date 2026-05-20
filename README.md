# Electricity Grid Failure & Outage Prediction

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

GIS + ML platform predicting power grid failure points across Nigerian Distribution Companies (DisCos) — enabling proactive maintenance to reduce unplanned outages and improve SAIDI/SAIFI scores.

---

## Problem Statement

Nigeria's electricity grid suffers chronic failures affecting 220 million people. DisCos deploy maintenance reactively — after faults occur. This system predicts failure probability per asset up to 90 days ahead, automating priority maintenance scheduling.

---

## Features

| Feature | Description |
|---------|-------------|
| Asset-level Failure Scoring | XGBoost probability score per transformer/feeder |
| Risk Classification | High / Medium / Low tier labelling |
| DisCo Comparison Dashboard | Risk breakdown across all 11 Nigerian DisCos |
| Maintenance Scheduler | Auto-prioritised work orders by risk score |
| Interactive Failure Map | Dark-theme Folium map with risk intensity layer |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Machine Learning | XGBoost, scikit-learn |
| Geospatial | GeoPandas, Folium |
| Data | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |

---

## Project Structure

```
electricity-grid-failure/
├── src/
│   ├── data_loader.py     # Grid asset and weather data ingestion
│   ├── model.py           # XGBoost training, prediction, maintenance scheduling
│   └── visualize.py       # Failure map, risk charts
├── data/raw/              # Grid topology, outage logs, weather data
├── models/                # Saved XGBoost model
├── config.yaml            # Model parameters, risk thresholds
├── main.py                # Pipeline entry point
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/Momahmoses/electricity-grid-failure.git
cd electricity-grid-failure
pip install -r requirements.txt
python main.py
```

---

## Data Sources

- NERC/NEPA grid topology and fault history logs
- TCN transmission line metadata
- NIMET weather station data (temperature, humidity, rainfall)
- DisCo asset registers (transformer age, capacity, load factor)

---

## Author

**Momah Moses** — Geospatial AI Engineer & Data Scientist
[GitHub](https://github.com/Momahmoses) · [Portfolio](https://momahmoses-ng-gis-portfolio.hf.space)
