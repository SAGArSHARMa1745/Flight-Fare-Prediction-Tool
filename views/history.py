
import streamlit as st
import pandas as pd


def render_history():

    st.title("Prediction History")

    st.caption(
        "Review your previously estimated flight fares."
    )

    st.divider()

    history = st.session_state.get(
        "prediction_history", []
    )

    if not history:

        st.info(
            "No prediction history available yet."
        )

        st.write(
            "Your saved flight predictions will appear here."
        )

        return

    df = pd.DataFrame(history)

    # Search flights
    search = st.text_input(
        "Search by airline or route",
        placeholder="Search flights..."
    )

    if search:

        mask = df.astype(str).apply(
            lambda column: column.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        df = df[mask]

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.caption(
            f"Total records: {len(df)}"
        )

    with col2:

        if st.button("Clear History"):

            st.session_state["prediction_history"] = []

            st.rerun()
