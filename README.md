# Electricity Grid Failure & Outage Prediction

Power grid maps + weather data + population demand + historical outages fed into XGBoost to predict failure points across Nigerian Distribution Companies (DisCos). Generates automated maintenance schedules to reduce downtime.

## Features
- Asset-level failure probability scoring
- Risk classification (High / Medium / Low)
- DisCo-level risk comparison dashboard
- Automated maintenance priority scheduling
- Interactive dark-theme grid failure map (Folium)

## Project Structure
```
electricity-grid-failure/
├── src/
│   ├── data_loader.py     # Grid asset and weather data generation
│   ├── model.py           # XGBoost training, prediction, maintenance scheduling
│   └── visualize.py       # Failure map, risk charts
├── data/raw/              # Grid topology, outage logs, weather data
├── models/                # Saved XGBoost model
├── outputs/               # Maps, predictions, maintenance schedule
├── config.yaml
├── main.py
└── requirements.txt
```

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Data Sources
| Layer | Source |
|-------|--------|
| Grid topology | NERC / DisCo asset registers |
| Outage logs | NERC Quarterly Reports |
| Weather | Nigeria Met Service / ERA5 |
| Population | WorldPop Nigeria |

## Output
- `outputs/grid_failure_map.html` — interactive high-risk asset map
- `outputs/failure_predictions.csv` — per-asset failure probabilities
- `outputs/maintenance_schedule.csv` — ranked maintenance actions
- `outputs/risk_distribution.png` — risk by DisCo chart

## Author
MOMAH MOSES .C.
