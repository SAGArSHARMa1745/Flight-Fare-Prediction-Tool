import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_model():
    model_path = BASE_DIR / "flight_fare_model.pkl"
    columns_path = BASE_DIR / "model_columns.pkl"
    model = joblib.load(model_path)
    model_columns = joblib.load(columns_path)
    return model, model_columns


@st.cache_data
def load_duration_data():
    duration_path = BASE_DIR / "flight_fare_data (1).csv"
    df = pd.read_csv(duration_path)
    duration_data = df.groupby(
        ["source_city", "destination_city", "stops"]
    )["duration"].median()
    return duration_data.to_dict()


def get_flight_duration(source, destination, stops):
    duration_data = load_duration_data()
    value = duration_data.get((source, destination, stops))
    if value is None:
        # The dataset may contain only the reverse direction for a route.
        reverse_value = duration_data.get((destination, source, stops))
        return reverse_value
    return value


def _training_category(value):
    """Convert display labels to the exact category spelling in the CSV."""
    if not isinstance(value, str):
        return value
    aliases = {
        "Air India": "Air_India",
        "Early Morning": "Early_Morning",
        "Late Night": "Late_Night",
    }
    return aliases.get(value, value)


def predict_fare(
    model, model_columns, airline, source, destination,
    flight_class, departure, arrival, stops, duration, days_left
):
    route = source + " to " + destination
    input_data = pd.DataFrame([{
        "airline": _training_category(airline),
        "source_city": source,
        "destination_city": destination,
        "class": flight_class,
        "departure_time": _training_category(departure),
        "arrival_time": _training_category(arrival),
        "stops": stops,
        "duration": duration,
        "days_left": days_left,
        "route": route,
    }])
    input_encoded = pd.get_dummies(input_data, dtype=int)
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
    return model.predict(input_encoded)[0]
