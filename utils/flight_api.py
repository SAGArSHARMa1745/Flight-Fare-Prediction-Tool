"""
SkyFare - live flight offers (Duffel API).

Provider choice
---------------
Amadeus Self-Service (the API named first in the brief) stopped issuing new
keys in 2026 and its self-service portal was decommissioned on 17 July 2026,
so it is not an option for a new project. Duffel is used instead:
https://duffel.com/docs/api/offer-requests

Modes
-----
* live     - a `duffel_live_...` token. Real offers, real prices.
* sandbox  - a `duffel_test_...` token. Duffel's test data. Schedules and
             prices are NOT realistic and must never be treated as fares.
* demo     - no token configured. A small fixed sample, always labelled as
             sample data. No network call is made.

This module never scrapes websites and never fabricates "live" prices.
Credentials come from Streamlit secrets (or the DUFFEL_ACCESS_TOKEN
environment variable) and are never written to the page.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

import requests

DUFFEL_OFFER_REQUEST_URL = "https://api.duffel.com/air/offer_requests"
DUFFEL_VERSION = "v2"
REQUEST_TIMEOUT_SECONDS = 45

CITY_TO_IATA = {
    "Delhi": "DEL",
    "Mumbai": "BOM",
    "Bangalore": "BLR",
    "Kolkata": "CCU",
    "Hyderabad": "HYD",
    "Chennai": "MAA",
}

CABIN_TO_DUFFEL = {"Economy": "economy", "Business": "business"}


# --------------------------------------------------------------------------
# Airline mapping: live carrier (IATA code) -> category used by the ML model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelAirline:
    """How a live carrier relates to a category in the trained model."""
    model_key: str      # value as it appears in the training data
    model_label: str    # value shown to the user
    basis: str          # "direct" | "approximate"
    note: str


AIRLINE_TO_MODEL = {
    "6E": ModelAirline("Indigo", "Indigo", "direct", "Same airline as the model category."),
    "AI": ModelAirline(
        "Air_India", "Air India", "direct",
        "Air India now also operates the former Vistara network, so a live "
        "Air India fare is compared with the Air India category.",
    ),
    "SG": ModelAirline("SpiceJet", "SpiceJet", "direct", "Same airline as the model category."),
    "IX": ModelAirline(
        "AirAsia", "AirAsia", "approximate",
        "AirAsia India was merged into Air India Express on 1 Oct 2024. "
        "The AirAsia category is only an approximate historical proxy.",
    ),
}

# Model categories that cannot be matched to a currently bookable airline.
MODEL_CATEGORY_STATUS = [
    ("AirAsia", "AirAsia India merged into Air India Express (1 Oct 2024). "
                "Approximate live equivalent: Air India Express (IX)."),
    ("GO_FIRST", "Go First has not operated since May 2023. "
                 "No live equivalent; never compared."),
    ("Vistara", "Vistara merged into Air India (12 Nov 2024) and is no longer "
                "sold as a separate airline. Live offers appear as Air India."),
    ("Indigo", "Operating. Compared directly."),
    ("SpiceJet", "Operating. Compared directly."),
    ("Air India", "Operating. Compared directly."),
]

# The training data only contains Business class for these categories.
BUSINESS_CAPABLE_MODEL_KEYS = {"Air_India", "Vistara"}


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------

@dataclass
class FlightOffer:
    offer_id: str
    airline_name: str
    airline_code: str
    flight_numbers: list
    origin: str
    destination: str
    departing_at: datetime
    arriving_at: datetime
    duration_minutes: Optional[int]
    stops: int
    cabin: str
    total_amount: float
    currency: str
    checked_bags: Optional[int] = None
    carry_on_bags: Optional[int] = None
    refundable: Optional[bool] = None
    refund_penalty: Optional[str] = None
    changeable: Optional[bool] = None
    change_penalty: Optional[str] = None
    expires_at: Optional[str] = None
    requires_instant_payment: Optional[bool] = None
    source: str = "duffel"


@dataclass
class SearchResult:
    mode: str                                   # "live" | "sandbox" | "demo"
    offers: list = field(default_factory=list)
    error_kind: Optional[str] = None            # see ERROR_* below
    error_message: Optional[str] = None
    raw_offer_count: int = 0
    excluded: dict = field(default_factory=dict)  # reason -> count
    params: dict = field(default_factory=dict)


ERROR_INVALID_ROUTE = "invalid_route"
ERROR_AUTH = "auth"
ERROR_RATE_LIMIT = "rate_limit"
ERROR_REQUEST = "bad_request"
ERROR_PROVIDER = "provider_unavailable"
ERROR_NETWORK = "network"
ERROR_UNEXPECTED = "unexpected"


# --------------------------------------------------------------------------
# Credentials
# --------------------------------------------------------------------------

def get_access_token() -> Optional[str]:
    """Read the Duffel token from Streamlit secrets, then the environment."""
    token = None
    try:
        import streamlit as st
        section = st.secrets.get("duffel", None)
        if section is not None:
            token = section.get("access_token")
    except Exception:
        token = None  # no secrets file, or no [duffel] section

    token = token or os.environ.get("DUFFEL_ACCESS_TOKEN")
    token = token.strip() if isinstance(token, str) else None
    return token or None


def mode_for_token(token: Optional[str]) -> str:
    if not token:
        return "demo"
    if token.startswith("duffel_test_"):
        return "sandbox"
    return "live"


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------

_ISO_DURATION = re.compile(
    r"^P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:\d+S)?)?$"
)


def parse_iso_duration_minutes(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    match = _ISO_DURATION.match(value)
    if not match:
        return None
    d = int(match.group("d") or 0)
    h = int(match.group("h") or 0)
    m = int(match.group("m") or 0)
    return d * 1440 + h * 60 + m


def _parse_dt(value: str) -> datetime:
    # Duffel returns local airport time, e.g. "2026-12-10T06:15:00"
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)


def _penalty_text(rule: Optional[dict]) -> Optional[str]:
    if not rule:
        return None
    amount, currency = rule.get("penalty_amount"), rule.get("penalty_currency")
    if amount and currency:
        return f"{currency} {float(amount):,.0f}"
    return None


def _baggage_totals(segments: list) -> tuple:
    """Smallest checked / carry-on allowance across segments (None = unknown)."""
    checked, carry = [], []
    for seg in segments:
        for pax in seg.get("passengers", []):
            c = k = 0
            seen = False
            for bag in pax.get("baggages", []) or []:
                seen = True
                if bag.get("type") == "checked":
                    c += int(bag.get("quantity", 0))
                elif bag.get("type") == "carry_on":
                    k += int(bag.get("quantity", 0))
            if seen:
                checked.append(c)
                carry.append(k)
    return (min(checked) if checked else None, min(carry) if carry else None)


def parse_offer(raw: dict, source: str = "duffel") -> FlightOffer:
    """Convert one Duffel offer into a FlightOffer. Raises on malformed data."""
    slice_ = raw["slices"][0]
    segments = slice_["segments"]
    first, last = segments[0], segments[-1]

    cabin = "unknown"
    pax = first.get("passengers") or []
    if pax:
        cabin = pax[0].get("cabin_class") or "unknown"

    flight_numbers = []
    for seg in segments:
        carrier = (seg.get("marketing_carrier") or {}).get("iata_code", "")
        number = seg.get("marketing_carrier_flight_number", "")
        flight_numbers.append(f"{carrier} {number}".strip())

    conditions = raw.get("conditions") or {}
    refund = conditions.get("refund_before_departure")
    change = conditions.get("change_before_departure")
    checked, carry = _baggage_totals(segments)
    payment = raw.get("payment_requirements") or {}

    owner = raw.get("owner") or {}
    return FlightOffer(
        offer_id=raw.get("id", ""),
        airline_name=owner.get("name", "Unknown"),
        airline_code=owner.get("iata_code", ""),
        flight_numbers=flight_numbers,
        origin=first["origin"]["iata_code"],
        destination=last["destination"]["iata_code"],
        departing_at=_parse_dt(first["departing_at"]),
        arriving_at=_parse_dt(last["arriving_at"]),
        duration_minutes=parse_iso_duration_minutes(slice_.get("duration")),
        stops=len(segments) - 1,
        cabin=cabin,
        total_amount=float(raw["total_amount"]),
        currency=raw["total_currency"],
        checked_bags=checked,
        carry_on_bags=carry,
        refundable=(refund or {}).get("allowed") if refund else None,
        refund_penalty=_penalty_text(refund),
        changeable=(change or {}).get("allowed") if change else None,
        change_penalty=_penalty_text(change),
        expires_at=raw.get("expires_at"),
        requires_instant_payment=payment.get("requires_instant_payment"),
        source=source,
    )


def _compatibility_problem(offer: FlightOffer, raw: dict, params: dict) -> Optional[str]:
    """Return a reason string if the offer does not match the search."""
    if len(raw.get("slices", [])) != 1:
        return "not a one-way itinerary"
    if offer.origin != params["origin_iata"] or offer.destination != params["destination_iata"]:
        return "different airports"
    if offer.departing_at.date() != params["departure_date"]:
        return "different departure date"
    if offer.cabin != params["cabin_api"]:
        return "different cabin class"
    return None


# --------------------------------------------------------------------------
# Demo data (clearly sample data - NOT live prices)
# --------------------------------------------------------------------------

# (code, airline, flight no., dep HH:MM, duration min, stops, INR price, checked bags, refundable)
_DEMO_ECONOMY = [
    ("IX", "Air India Express", "IX 1001", "05:45", 155, 0, 5050, 0, False),
    ("SG", "SpiceJet",          "SG 2002", "09:30", 160, 0, 5310, 1, False),
    ("6E", "IndiGo",            "6E 3003", "13:10", 150, 0, 5480, 0, False),
    ("QP", "Akasa Air",         "QP 4004", "17:20", 155, 0, 5890, 1, False),
    ("AI", "Air India",         "AI 5005", "20:05", 160, 0, 6120, 1, True),
]
_DEMO_BUSINESS = [
    ("AI", "Air India", "AI 6006", "08:15", 160, 0, 21500, 2, True),
]


def build_demo_offers(origin_iata: str, destination_iata: str,
                      departure_date: date, cabin_api: str) -> list:
    rows = _DEMO_BUSINESS if cabin_api == "business" else _DEMO_ECONOMY
    offers = []
    for i, (code, name, number, dep, mins, stops, price, bags, refundable) in enumerate(rows):
        hh, mm = map(int, dep.split(":"))
        departing = datetime(departure_date.year, departure_date.month,
                             departure_date.day, hh, mm)
        arriving = departing + timedelta(minutes=mins)
        offers.append(FlightOffer(
            offer_id=f"demo_{i + 1}",
            airline_name=name, airline_code=code, flight_numbers=[number],
            origin=origin_iata, destination=destination_iata,
            departing_at=departing, arriving_at=arriving,
            duration_minutes=mins, stops=stops, cabin=cabin_api,
            total_amount=float(price), currency="INR",
            checked_bags=bags, carry_on_bags=1, refundable=refundable,
            source="demo",
        ))
    return offers


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

def _error_result(mode: str, kind: str, message: str, params: dict) -> SearchResult:
    return SearchResult(mode=mode, error_kind=kind, error_message=message, params=params)


def _provider_message(response: requests.Response) -> str:
    try:
        errors = response.json().get("errors") or []
        if errors:
            return errors[0].get("message") or errors[0].get("title") or ""
    except Exception:
        pass
    return ""


def search_flights(source_city: str, destination_city: str,
                   departure_date: date, travel_class: str,
                   token: Optional[str] = None,
                   session: Optional[requests.Session] = None) -> SearchResult:
    """
    Search one-way offers for one adult. Never raises; problems are returned
    in SearchResult.error_kind / error_message.
    `token` and `session` are injectable for testing; by default the token is
    read from Streamlit secrets.
    """
    token = token if token is not None else get_access_token()
    mode = mode_for_token(token)

    origin = CITY_TO_IATA.get(source_city)
    destination = CITY_TO_IATA.get(destination_city)
    params = {
        "source_city": source_city, "destination_city": destination_city,
        "origin_iata": origin, "destination_iata": destination,
        "departure_date": departure_date, "travel_class": travel_class,
        "cabin_api": CABIN_TO_DUFFEL.get(travel_class),
    }

    if not origin or not destination or not params["cabin_api"]:
        return _error_result(mode, ERROR_INVALID_ROUTE,
                             "That city or cabin class is not supported.", params)
    if origin == destination:
        return _error_result(mode, ERROR_INVALID_ROUTE,
                             "Source and destination cannot be the same.", params)
    if departure_date <= date.today():
        return _error_result(mode, ERROR_INVALID_ROUTE,
                             "Choose a departure date after today.", params)

    if mode == "demo":
        offers = build_demo_offers(origin, destination, departure_date, params["cabin_api"])
        return SearchResult(mode="demo", offers=offers, raw_offer_count=len(offers), params=params)

    body = {"data": {
        "slices": [{"origin": origin, "destination": destination,
                    "departure_date": departure_date.isoformat()}],
        "passengers": [{"type": "adult"}],
        "cabin_class": params["cabin_api"],
        "max_connections": 2,
    }}
    headers = {
        "Authorization": f"Bearer {token}",
        "Duffel-Version": DUFFEL_VERSION,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    http = session or requests
    try:
        response = http.post(
            DUFFEL_OFFER_REQUEST_URL, json=body, headers=headers,
            params={"return_offers": "true"}, timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout:
        return _error_result(mode, ERROR_NETWORK,
                             "The flight provider took too long to respond. Please try again.", params)
    except requests.exceptions.RequestException:
        return _error_result(mode, ERROR_NETWORK,
                             "Could not reach the flight provider. Check your internet connection.", params)

    status = response.status_code
    detail = _provider_message(response)
    if status in (401, 403):
        return _error_result(mode, ERROR_AUTH,
                             "The flight provider rejected the access token. "
                             "Check the Duffel token in your Streamlit secrets.", params)
    if status == 429:
        return _error_result(mode, ERROR_RATE_LIMIT,
                             "Too many searches in a short time. Wait a minute and try again.", params)
    if status in (400, 422):
        return _error_result(mode, ERROR_REQUEST,
                             "The provider could not process this search"
                             + (f": {detail}" if detail else "."), params)
    if status >= 500:
        return _error_result(mode, ERROR_PROVIDER,
                             "The flight provider is temporarily unavailable. Try again later.", params)
    if status >= 300:
        return _error_result(mode, ERROR_UNEXPECTED,
                             f"Unexpected response from the flight provider (HTTP {status}).", params)

    try:
        raw_offers = response.json()["data"].get("offers", [])
    except Exception:
        return _error_result(mode, ERROR_UNEXPECTED,
                             "The flight provider returned data in an unexpected format.", params)

    offers, excluded = [], {}
    for raw in raw_offers:
        try:
            offer = parse_offer(raw)
        except Exception:
            excluded["unreadable offer"] = excluded.get("unreadable offer", 0) + 1
            continue
        problem = _compatibility_problem(offer, raw, params)
        if problem:
            excluded[problem] = excluded.get(problem, 0) + 1
            continue
        offers.append(offer)

    offers.sort(key=lambda o: o.total_amount)
    return SearchResult(mode=mode, offers=offers, raw_offer_count=len(raw_offers),
                        excluded=excluded, params=params)
