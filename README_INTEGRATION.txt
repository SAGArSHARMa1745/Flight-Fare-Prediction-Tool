SKYFARE - INTEGRATED FLIGHT COMPARISON

1) Copy this folder's contents into your existing project folder.
2) KEEP your existing flight_fare_model.pkl and model_columns.pkl in the project root.
   They are intentionally not included in this ZIP.
3) Keep your existing .streamlit/secrets.toml (do not replace it).
4) Install dependencies: pip install -r requirements.txt
5) Run: streamlit run app.py

COMPARISON PAGE MODES
- No Duffel token: DEMO mode. The sample prices are illustrative only, NOT live fares.
- duffel_test_ token: SANDBOX mode. Test data is not real pricing.
- duffel_live_ token: requests live offers, subject to Duffel account approval and route/airline coverage.

To enable Duffel, merge this section into your existing .streamlit/secrets.toml,
without deleting your existing [auth] section:

[duffel]
access_token = "YOUR_DUFFEL_TOKEN"

Do not share or upload your secrets.toml.

IMPORTANT DATA NOTES
- The model training categories use Air_India, Early_Morning and Late_Night.
  The prediction helper now maps the friendly UI labels to these exact values.
- The training data contains 1-49 days-left values; the prediction slider is limited accordingly.
- Prediction history is still stored in Streamlit session state, not a permanent database.
- Duffel offers may not include every airline or route in India. No live fare is promised.
- Demo offers are fictional sample rows, visibly labelled DEMO; do not use them to plan travel.
