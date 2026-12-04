# RouteRanker - Delhi Transit Intelligence Dashboard
A Streamlit dashboard for Delhi public bus services using GTFS schedules and aggregated October 2026 ticketing observations.

## Scope
Delhi only. This dashboard reads precomputed analytical outputs. It does not retrain models, modify schedules, or implement operational changes.

## Dashboard Contents
- Route features and scheduled-service intensity
- Route screening and headway summaries
- Frequency simulation scenarios
- Aggregated ticketing observations
- Schedule-versus-ticket comparisons
- Passenger-model evaluation
- Clustering and classification evaluation

## Data Interpretation
- GTFS represents scheduled service, not proof that a bus operated.
- Ticketing figures are recorded observations, not complete passenger demand or vehicle occupancy.
- Missing ticket observations must not be interpreted as zero passengers.
- Ticketing data covers October 1-31, 2026.
- Frequency simulations are analytical scenarios, not implemented changes.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud
Deploy from branch main using app.py as the app entry point.

## Project Structure
- app.py
- requirements.txt
- external_data/
- processed_data/

Raw October ticketing data and unused model artifacts are excluded.
