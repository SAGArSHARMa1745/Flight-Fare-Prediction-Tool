
import streamlit as st
from pathlib import Path

from components.sidebar import render_sidebar

from views.dashboard import render_dashboard
from views.prediction import render_prediction
from views.history import render_history
from views.comparison import render_comparison

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SkyFare | Flight Intelligence",
    page_icon="✈️",
    layout="wide"
)






# ---------------- LOAD CSS ----------------

BASE_DIR = Path(__file__).resolve().parent

possible_paths = [
    BASE_DIR / "assets" / "style.css",
    BASE_DIR.parent / "assets" / "style.css"
]

css_path = next(
    (path for path in possible_paths if path.exists()),
    None
)

if css_path:
    with open(css_path, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )
else:
    st.warning("Custom CSS not found. Using default styling.")





# ---------------- GOOGLE AUTHENTICATION ----------------

if not st.user.is_logged_in:

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("# SKYFARE")

        st.title("Your Journey,")
        st.title("Your Best Fare.")

        st.write(
            "Discover smarter flight fare estimates "
            "powered by Machine Learning."
        )

        st.caption("FLIGHT INTELLIGENCE PLATFORM")

    with right:

        st.markdown("### Welcome to SkyFare")

        st.write("Sign in to access your dashboard.")

        if st.button(
            "Continue with Google",
            use_container_width=True
        ):
            st.login()

    st.stop()


# ---------------- USER DETAILS ----------------

user_email = st.user.get("email", "User")


# ---------------- SESSION HISTORY ----------------

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []


# ---------------- SIDEBAR ----------------

selected_page = render_sidebar(user_email)


# ---------------- PAGE NAVIGATION ----------------

if selected_page == "Dashboard":

    render_dashboard(user_email)


elif selected_page == "Flight Prediction":

    render_prediction()


elif selected_page == "Flight Comparison":

    render_comparison()

elif selected_page == "Prediction History":

    render_history()
