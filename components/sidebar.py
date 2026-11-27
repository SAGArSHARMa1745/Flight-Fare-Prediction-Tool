
import streamlit as st


def render_sidebar(user_email):

    with st.sidebar:

        st.markdown("## SKYFARE")
        st.caption("FLIGHT INTELLIGENCE")

        st.divider()

        selected_page = st.radio(
            "NAVIGATION",
            [
                "Dashboard",
                "Flight Prediction",
                "Flight Comparison",
                "Prediction History"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        st.caption("SIGNED IN AS")
        st.write(user_email)

        if st.button("Sign Out", use_container_width=True):
            st.logout()

    return selected_page
