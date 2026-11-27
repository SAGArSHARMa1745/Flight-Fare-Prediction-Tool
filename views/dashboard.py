
import streamlit as st
import pandas as pd


def render_dashboard(user_email):

    # Page heading
    st.title("Overview")

    st.caption("Your personal flight intelligence dashboard.")

    st.write(f"Welcome back, {user_email}")

    st.divider()

    # Get prediction history
    history = st.session_state.get("prediction_history", [])

    total_predictions = len(history)

    if total_predictions > 0:
        average_fare = sum(
            item["fare"] for item in history
        ) / total_predictions
    else:
        average_fare = 0

    # Dashboard metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Predictions",
            total_predictions
        )

    with col2:
        st.metric(
            "Average Estimated Fare",
            f"₹{average_fare:,.0f}"
        )

    with col3:
        st.metric(
            "Account Status",
            "Active"
        )

    st.divider()

    # Recent activity
    st.subheader("Recent Predictions")

    if history:

        recent_history = history[-5:][::-1]

        df = pd.DataFrame(recent_history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No predictions yet. Your recent flight predictions "
            "will appear here."
        )

    st.divider()

    st.caption(
        "SKYFARE  |  Flight Intelligence Platform"
    )
