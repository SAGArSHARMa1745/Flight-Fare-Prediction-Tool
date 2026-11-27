"""
SkyFare - Flight Comparison page.

Compares the existing ML fare estimate (utils.predictor.predict_fare, used
unchanged) with live offers from the flight API (utils.flight_api).
"""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from utils.flight_api import (
    AIRLINE_TO_MODEL,
    BUSINESS_CAPABLE_MODEL_KEYS,
    CITY_TO_IATA,
    MODEL_CATEGORY_STATUS,
    get_access_token,
    mode_for_token,
    search_flights,
)
from utils.predictor import load_model, predict_fare

CITIES = list(CITY_TO_IATA.keys())
MODEL_MAX_DAYS_LEFT = 49   # the training data only covers 1-49 days before departure
MIN_OFFERS_FOR_AVERAGE = 3

# Same palette as assets/style.css; scoped to this page only.
PAGE_CSS = """
<style>
.sf-banner {
    background: #FFFFFF; border: 1px solid #E5E8ED; border-left: 4px solid #547A9D;
    border-radius: 6px; padding: 12px 16px; margin: 4px 0 18px 0;
    color: #252B35; font-size: 0.92rem; line-height: 1.5;
}
.sf-banner.sf-warn { border-left-color: #B7791F; }
.sf-banner b { color: #202A38; letter-spacing: 0.04em; }
.stButton > button p { color: #FFFFFF !important; }
.stButton > button:focus:not(:active),
.stButton > button:active { color: #FFFFFF !important; background-color: #3E6386; }
.sf-section {
    color: #87909D; font-size: 0.74rem; letter-spacing: 0.12em;
    text-transform: uppercase; margin: 26px 0 6px 0; font-weight: 600;
}
</style>
"""


# --------------------------------------------------------------------------
# Mapping a live offer onto the inputs of the existing ML model
# --------------------------------------------------------------------------

def _time_bucket(hour: int) -> str:
    """Time-of-day buckets as used by the training data (underscore form)."""
    if 4 <= hour < 8:
        return "Early_Morning"
    if 8 <= hour < 12:
        return "Morning"
    if 12 <= hour < 16:
        return "Afternoon"
    if 16 <= hour < 20:
        return "Evening"
    if hour >= 20:
        return "Night"
    return "Late_Night"


def _stops_key(stops: int) -> str:
    return {0: "zero", 1: "one"}.get(stops, "two_or_more")


def _estimate_for_offer(model, columns, offer, travel_class, days_left):
    """
    Returns (estimate_or_None, basis_label, basis_kind, note).
    basis_kind: "direct" | "approximate" | "none"
    """
    mapping = AIRLINE_TO_MODEL.get(offer.airline_code)
    if mapping is None:
        return None, "No model category", "none", (
            f"{offer.airline_name} is not one of the airlines the model was trained on."
        )
    if travel_class == "Business" and mapping.model_key not in BUSINESS_CAPABLE_MODEL_KEYS:
        return None, "No Business data", "none", (
            f"The training data has no Business fares for {mapping.model_label}."
        )
    if model is None or offer.duration_minutes is None:
        return None, "Estimate unavailable", "none", ""

    # NOTE: category values use the underscore spelling found in the training
    # data ("Air_India", "Early_Morning"), which is what model_columns.pkl expects.
    estimate = predict_fare(
        model=model,
        model_columns=columns,
        airline=mapping.model_key,
        source=_city_for_iata(offer.origin),
        destination=_city_for_iata(offer.destination),
        flight_class=travel_class,
        departure=_time_bucket(offer.departing_at.hour),
        arrival=_time_bucket(offer.arriving_at.hour),
        stops=_stops_key(offer.stops),
        duration=offer.duration_minutes / 60,
        days_left=days_left,
    )
    label = "Direct" if mapping.basis == "direct" else "Approximate"
    return float(estimate), label, mapping.basis, mapping.note


def _city_for_iata(code):
    for city, iata in CITY_TO_IATA.items():
        if iata == code:
            return city
    return code


def build_rows(result, model, columns, travel_class, days_left):
    """One dict per live offer, with its ML estimate when one is valid."""
    rows = []
    for offer in result.offers:
        if result.mode == "sandbox":
            est, label, kind, note = None, "Sandbox data", "none", "Duffel test data, not real fares."
        else:
            est, label, kind, note = _estimate_for_offer(
                model, columns, offer, travel_class, days_left
            )
        rows.append({"offer": offer, "estimate": est, "basis": label,
                     "kind": kind, "note": note})
    return rows


# --------------------------------------------------------------------------
# Fare analysis (pure function, no Streamlit)
# --------------------------------------------------------------------------

def analyse(rows, mode, include_approximate=False):
    inr = [r for r in rows if r["offer"].currency == "INR"]
    out = {"lowest": None, "average": None, "n_inr": len(inr),
           "compared": 0, "est_mean": None, "live_mean": None,
           "diff": None, "diff_pct": None}
    if mode == "sandbox" or not inr:
        return out

    out["lowest"] = min(inr, key=lambda r: r["offer"].total_amount)["offer"]
    if len(inr) >= MIN_OFFERS_FOR_AVERAGE:
        out["average"] = sum(r["offer"].total_amount for r in inr) / len(inr)

    allowed = {"direct"} | ({"approximate"} if include_approximate else set())
    comparable = [r for r in inr if r["estimate"] is not None and r["kind"] in allowed]
    out["compared"] = len(comparable)
    if comparable:
        live_mean = sum(r["offer"].total_amount for r in comparable) / len(comparable)
        est_mean = sum(r["estimate"] for r in comparable) / len(comparable)
        out.update(live_mean=live_mean, est_mean=est_mean,
                   diff=live_mean - est_mean,
                   diff_pct=(live_mean - est_mean) / est_mean * 100 if est_mean else None)
    return out


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------

def _money(amount, currency="INR"):
    if amount is None:
        return "-"
    if currency == "INR":
        return f"₹{amount:,.0f}"
    return f"{currency} {amount:,.2f}"


def _duration(minutes):
    if minutes is None:
        return "-"
    return f"{minutes // 60}h {minutes % 60:02d}m"


def _arrival_text(offer):
    text = offer.arriving_at.strftime("%H:%M")
    days = (offer.arriving_at.date() - offer.departing_at.date()).days
    return f"{text} (+{days})" if days > 0 else text


def _bag_text(n):
    if n is None:
        return "Not stated"
    return f"{n} included" if n > 0 else "None included"


def _refund_text(offer):
    if offer.refundable is None:
        return "Not stated"
    if not offer.refundable:
        return "No"
    return f"Yes ({offer.refund_penalty} fee)" if offer.refund_penalty else "Yes"


def _stops_text(n):
    return "Non-stop" if n == 0 else f"{n} stop" + ("s" if n > 1 else "")


def _banner(html, warn=False):
    cls = "sf-banner sf-warn" if warn else "sf-banner"
    st.markdown(f'<div class="{cls}">{html}</div>', unsafe_allow_html=True)


def _mode_banner(mode):
    if mode == "demo":
        _banner(
            "<b>DEMO MODE</b> &nbsp; No flight API is connected. The offers below are a "
            "small fixed sample for previewing this page. They are <b>not live fares</b> "
            "and must not be used to plan a trip. Add a Duffel access token to see real offers.",
            warn=True,
        )
    elif mode == "sandbox":
        _banner(
            "<b>SANDBOX</b> &nbsp; A Duffel <i>test</i> token is configured. Test data has "
            "unrealistic schedules and prices, so no ML comparison is shown. "
            "Use a live token for real offers.",
            warn=True,
        )
    else:
        _banner("<b>LIVE OFFERS</b> &nbsp; Prices are retrieved from the Duffel flight API "
                "when you search.")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

def render_comparison():
    st.markdown(PAGE_CSS, unsafe_allow_html=True)

    st.title("Flight Comparison")
    st.caption(
        "Compare available flight offers with the SkyFare fare estimate "
        "for the same journey."
    )
    st.divider()

    # Filled in below, once we know which mode the displayed results came from.
    banner_slot = st.empty()

    # ---- search form ----------------------------------------------------
    st.markdown('<div class="sf-section">Journey</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1])
    with c1:
        source = st.selectbox("From", CITIES, index=0, key="cmp_source")
    with c2:
        destination = st.selectbox("To", CITIES, index=1, key="cmp_dest")
    with c3:
        tomorrow = date.today() + timedelta(days=1)
        departure_date = st.date_input(
            "Departure date", value=date.today() + timedelta(days=14),
            min_value=tomorrow, max_value=date.today() + timedelta(days=330),
            key="cmp_date",
        )
    with c4:
        travel_class = st.selectbox("Travel class", ["Economy", "Business"], key="cmp_class")

    if source == destination:
        st.error("Source and destination cannot be the same.")

    search_clicked = st.button(
        "Search flights", disabled=(source == destination), key="cmp_search"
    )

    if search_clicked:
        days_left = (departure_date - date.today()).days
        with st.spinner("Searching available flights..."):
            result = search_flights(source, destination, departure_date, travel_class)

            model = columns = None
            model_error = None
            try:
                model, columns = load_model()
            except Exception:
                model_error = ("The ML model files could not be loaded, so fare "
                               "estimates are unavailable. Live offers are still shown.")

            rows = build_rows(result, model, columns, travel_class, days_left) \
                if not result.error_kind else []

        st.session_state["comparison_state"] = {
            "result": result, "rows": rows, "days_left": days_left,
            "model_error": model_error,
        }

    state = st.session_state.get("comparison_state")

    with banner_slot.container():
        _mode_banner(state["result"].mode if state
                     else mode_for_token(get_access_token()))

    if not state:
        st.info("Choose a journey and select Search flights.")
        _render_footer()
        return

    result, rows = state["result"], state["rows"]
    p = result.params

    st.markdown(
        f'<div class="sf-section">Results: {p["source_city"]} to {p["destination_city"]}'
        f' &nbsp;|&nbsp; {p["departure_date"].strftime("%d %b %Y")}'
        f' &nbsp;|&nbsp; {p["travel_class"]}</div>',
        unsafe_allow_html=True,
    )

    # ---- error states ---------------------------------------------------
    if result.error_kind:
        if result.error_kind == "invalid_route":
            st.error(result.error_message)
        elif result.error_kind in ("rate_limit", "network", "provider_unavailable"):
            st.warning(result.error_message)
        else:
            st.error(result.error_message)
        _render_footer()
        return

    if state["model_error"]:
        st.warning(state["model_error"])
    if state["days_left"] > MODEL_MAX_DAYS_LEFT:
        st.warning(
            f"The ML model was trained on bookings made 1 to {MODEL_MAX_DAYS_LEFT} days "
            f"before departure. This search is {state['days_left']} days ahead, so the "
            "estimate is an extrapolation and should be treated with extra caution."
        )

    if not rows:
        st.info(
            "No flights were found for this route, date and class. "
            "Try a different date or travel class."
        )
        _render_exclusions(result)
        _render_footer()
        return

    # ---- fare analysis --------------------------------------------------
    include_approx = False
    if result.mode != "sandbox":
        include_approx = st.checkbox(
            "Include approximate airline matches (Air India Express vs AirAsia) in the analysis",
            value=False, key="cmp_include_approx",
            help="AirAsia India no longer exists as a separate airline. Matching it to "
                 "Air India Express is only a rough proxy, so it is off by default.",
        )
    summary = analyse(rows, result.mode, include_approx)
    _render_summary(result, summary)

    # ---- offers table ---------------------------------------------------
    st.markdown('<div class="sf-section">Available offers</div>', unsafe_allow_html=True)
    table = pd.DataFrame([{
        "Airline": r["offer"].airline_name,
        "Flight": ", ".join(r["offer"].flight_numbers),
        "Departs": r["offer"].departing_at.strftime("%H:%M"),
        "Arrives": _arrival_text(r["offer"]),
        "Duration": _duration(r["offer"].duration_minutes),
        "Stops": _stops_text(r["offer"].stops),
        "Price": r["offer"].total_amount,
        "Currency": r["offer"].currency,
        "SkyFare estimate (₹)": r["estimate"] if r["offer"].currency == "INR" else None,
        "Live minus estimate (₹)": (r["offer"].total_amount - r["estimate"])
            if (r["estimate"] is not None and r["offer"].currency == "INR") else None,
        "Difference %": ((r["offer"].total_amount - r["estimate"]) / r["estimate"] * 100)
            if (r["estimate"] is not None and r["offer"].currency == "INR") else None,
        "Checked bag": _bag_text(r["offer"].checked_bags),
        "Refundable": _refund_text(r["offer"]),
        "Comparison": r["basis"],
    } for r in rows])

    st.dataframe(
        table, use_container_width=True, hide_index=True,
        column_config={
            "Price": st.column_config.NumberColumn("Price", format="%.0f"),
            "SkyFare estimate (₹)": st.column_config.NumberColumn(format="%.0f"),
            "Live minus estimate (₹)": st.column_config.NumberColumn(format="%+.0f"),
            "Difference %": st.column_config.NumberColumn(format="%+.1f%%"),
        },
    )
    if result.mode == "demo":
        st.caption("Demo sample data. Not live fares.")
    st.caption(
        "Live minus estimate is positive when the live offer costs more than the ML estimate. "
        "Offers differ in baggage, refund and change rules, so compare like with like."
    )
    _render_exclusions(result)

    # ---- offer details --------------------------------------------------
    st.markdown('<div class="sf-section">Offer details</div>', unsafe_allow_html=True)
    labels = [
        f'{r["offer"].airline_name} {", ".join(r["offer"].flight_numbers)}  |  '
        f'{r["offer"].departing_at.strftime("%H:%M")}  |  '
        f'{_money(r["offer"].total_amount, r["offer"].currency)}'
        for r in rows
    ]
    choice = st.selectbox("Select an offer", range(len(rows)),
                          format_func=lambda i: labels[i], key="cmp_offer_pick")
    _render_offer_details(rows[choice], result.mode)

    _render_footer()


def _render_summary(result, s):
    st.markdown('<div class="sf-section">Fare analysis</div>', unsafe_allow_html=True)

    if result.mode == "sandbox":
        st.info("Fare analysis is disabled because sandbox data is not real pricing.")
        return

    if s["n_inr"] == 0:
        st.info("The offers returned are not priced in INR, so they cannot be compared "
                "with the ML estimate. No currency conversion is applied.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        lowest = s["lowest"]
        st.metric("Lowest available offer", _money(lowest.total_amount))
        st.caption(f"{lowest.airline_name}, {lowest.flight_numbers[0]}")
    with c2:
        if s["average"] is not None:
            st.metric("Average of offers", _money(s["average"]))
            st.caption(f'Across {s["n_inr"]} offers')
        else:
            st.metric("Average of offers", "-")
            st.caption(f"Needs at least {MIN_OFFERS_FOR_AVERAGE} offers")
    with c3:
        if s["est_mean"] is not None:
            st.metric("SkyFare estimate", _money(s["est_mean"]))
            st.caption(f'Average over {s["compared"]} comparable offer(s)')
        else:
            st.metric("SkyFare estimate", "-")
            st.caption("No comparable offers")

    if s["diff"] is None:
        st.info(
            "None of these offers can be compared with the ML model. "
            "The airline may not be in the training data, or the model has no data "
            "for this cabin class."
        )
        return

    d1, d2, d3 = st.columns(3)
    with d1:
        sign = "+" if s["diff"] >= 0 else "-"
        st.metric("Live minus estimate", f'{sign}₹{abs(s["diff"]):,.0f}')
        st.caption("Average live price of comparable offers minus the ML estimate")
    with d2:
        st.metric("Difference", f'{s["diff_pct"]:+.1f}%')
        st.caption("Relative to the ML estimate")
    with d3:
        st.metric("Offers compared", s["compared"])
        st.caption("Same route, date, class and a matching airline")

    if result.mode == "demo":
        st.caption("Demo mode: this analysis uses sample prices and is illustrative only.")


def _render_offer_details(row, mode):
    o = row["offer"]
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{o.airline_name}**  \n{', '.join(o.flight_numbers)}")
        st.write(f"{o.origin} to {o.destination}, {_stops_text(o.stops).lower()}")
        st.write(f'Departs {o.departing_at.strftime("%d %b %Y, %H:%M")} '
                 f'| Arrives {o.arriving_at.strftime("%d %b %Y, %H:%M")} (local times)')
        st.write(f"Duration {_duration(o.duration_minutes)} | Cabin {o.cabin.replace('_', ' ')}")
        st.write(f"Total price (1 adult, taxes included): "
                 f"{_money(o.total_amount, o.currency)}")
    with right:
        st.write(f"Checked baggage: {_bag_text(o.checked_bags)}")
        st.write(f"Cabin baggage: {_bag_text(o.carry_on_bags)}")
        st.write(f"Refund before departure: {_refund_text(o)}")
        if o.changeable is not None:
            change = "Yes" if o.changeable else "No"
            if o.changeable and o.change_penalty:
                change += f" ({o.change_penalty} fee)"
            st.write(f"Changes before departure: {change}")
        if o.expires_at:
            st.write(f"Offer valid until: {o.expires_at.replace('T', ' ')[:16]} UTC")
        if o.requires_instant_payment:
            st.write("Payment is required immediately to hold this fare.")
        if mode != "demo":
            st.caption(f"Offer reference: {o.offer_id}")
    if row["note"]:
        st.caption(f"Model comparison: {row['note']}")
    st.caption(
        "SkyFare does not sell or book tickets. Use the airline or a travel agent "
        "to purchase; the fare may change before you do."
    )


def _render_exclusions(result):
    if result.excluded:
        parts = [f"{n} ({reason})" for reason, n in result.excluded.items()]
        st.caption("Offers hidden because they do not match your search: " + "; ".join(parts) + ".")


def _render_footer():
    st.markdown('<div class="sf-section">How to read this</div>', unsafe_allow_html=True)
    st.write(
        "The SkyFare estimate comes from a machine learning model trained on a historical "
        "dataset of domestic fares between six Indian cities. It is an estimate, "
        "**not a guaranteed or bookable price**. Live offers are the fares an airline "
        "quoted through the flight API at the moment you searched, and they change."
    )
    with st.expander("Airline categories in the ML model"):
        st.write(
            "Some airlines in the training data have merged or stopped flying, so they "
            "are matched to live airlines carefully:"
        )
        for name, text in MODEL_CATEGORY_STATUS:
            st.write(f"**{name}**: {text}")
        st.caption("Business class estimates exist only for Air India and Vistara, "
                   "the only airlines with Business fares in the training data. "
                   "Airlines with no model category (for example Akasa Air) are shown "
                   "with their live price but no estimate.")
    st.divider()
    st.caption("SKYFARE  |  Flight Intelligence Platform")
