import os
from datetime import datetime, timedelta, timezone

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from bson import ObjectId
from pymongo.errors import PyMongoError
from streamlit.errors import StreamlitSecretNotFoundError

from storage import (
    UserAlreadyExistsError,
    add_vehicle,
    authenticate_user,
    confirm_failure,
    connect_to_mongodb,
    get_assessments,
    get_confirmed_failures,
    get_open_assessments,
    register_user,
    save_assessment,
    summarize_confirmed_failures,
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AutoGuard AI",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def configured_value(name, default=None):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default


@st.cache_resource
def get_database(uri, database_name):
    return connect_to_mongodb(uri, database_name)


mongo_uri = configured_value("MONGODB_URI")
database_name = configured_value("MONGODB_DATABASE", "autoguard")

if not mongo_uri:
    st.title("MongoDB setup required")
    st.info(
        "AutoGuard stores accounts, registered cars, predictions, and confirmed "
        "failure reports in MongoDB. Configure MONGODB_URI before using the app."
    )
    st.markdown("Set `MONGODB_URI` in your environment or Streamlit secrets.")
    st.code(
        'MONGODB_URI = "mongodb+srv://<user>:<password>@<cluster>/"\n'
        'MONGODB_DATABASE = "autoguard"',
        language="toml",
    )
    st.stop()

try:
    database = get_database(mongo_uri, database_name)
except PyMongoError as exc:
    st.error(
        f"MongoDB connection failed ({type(exc).__name__}). "
        "Check the connection string, network access, and database permissions."
    )
    st.stop()

# ==================================================
# LOAD MODEL
# ==================================================

model = joblib.load("models/random_forest_model.pkl")

DEFAULT_INPUTS = {
    "vehicle_age": 5.0,
    "mileage": 50000,
    "months_since_service": 6,
    "previous_repair_history": 0,
    "engine_temperature": 85.0,
    "battery_voltage": 12.7,
    "engine_vibration": 0.8,
}


def reset_assessment():
    st.session_state.update(DEFAULT_INPUTS)

    for key in (
        "analyzed",
        "risk_percentage",
        "risk_level",
        "risk_color",
        "recommendation",
        "risk_message",
        "prediction",
        "vehicle_inputs",
        "assessment_id",
    ):
        st.session_state.pop(key, None)


for input_key, default_value in DEFAULT_INPUTS.items():
    if input_key not in st.session_state:
        st.session_state[input_key] = default_value


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

:root {
    color-scheme: dark;
    --bg: #080d18;
    --surface: #101827;
    --surface-raised: #151f31;
    --text: #eef4ff;
    --muted: #94a3b8;
    --border: #25334a;
    --primary: #4f8cff;
    --primary-dark: #3478f6;
    --success: #4ade80;
    --warning: #fbbf24;
    --danger: #f87171;
}

.stApp {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(35, 83, 150, 0.18), transparent 34rem),
        radial-gradient(ellipse at 92% 18%, rgba(15, 118, 110, 0.08), transparent 28rem),
        var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.block-container {
    max-width: 1440px;
    padding: 1.75rem 2.5rem 3.5rem;
}

h1, h2, h3, h4, p, label {
    color: var(--text);
}

h2 {
    font-size: 1.55rem;
    letter-spacing: -0.035em;
    font-weight: 700;
}

h3 {
    font-size: 1.05rem;
    letter-spacing: -0.02em;
    font-weight: 650;
}

header[data-testid="stHeader"] {
    background: rgba(8, 13, 24, 0.96);
}

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
    transition: border-color 160ms ease, transform 160ms ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #3b5272;
    transform: translateY(-2px);
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-size: 13px;
}

div[data-testid="stMetricValue"] {
    color: #f8fafc;
    font-size: 22px;
}

div[data-testid="stForm"] {
    background: linear-gradient(160deg, rgba(17, 27, 44, 0.98), rgba(13, 22, 36, 0.98));
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 28px;
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.2);
}

.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    min-height: 52px;
    border-radius: 11px;
    background: linear-gradient(105deg, #3478f6, #4f8cff);
    color: white;
    font-size: 15px;
    font-weight: 700;
    border: 1px solid #5b95ff;
    box-shadow: 0 8px 20px rgba(52, 120, 246, 0.2);
    transition: background 160ms ease, box-shadow 160ms ease, transform 160ms ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(105deg, #2565dc, #3e81f6);
    color: white;
    border-color: #83b1ff;
    box-shadow: 0 10px 24px rgba(52, 120, 246, 0.3);
    transform: translateY(-2px);
}

.stButton > button:active,
.stFormSubmitButton > button:active {
    transform: translateY(0);
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    min-height: 44px;
    border-radius: 10px;
    background: var(--surface-raised);
    border-color: var(--border);
    transition: border-color 150ms ease, box-shadow 150ms ease;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(79, 140, 255, 0.16);
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] *,
textarea {
    color: var(--text);
}

div[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: var(--border);
}

div[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

div[data-testid="stRadio"] > div {
    gap: 10px;
}

div[data-testid="stRadio"] label {
    background: var(--surface-raised);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 12px;
    transition: background 150ms ease, border-color 150ms ease;
}

div[data-testid="stRadio"] label:hover {
    background: #1b2b43;
    border-color: #3c5372;
}

.stButton > button[kind="secondary"] {
    background: var(--surface-raised);
    color: #d7e1ef;
    border-color: var(--border);
    box-shadow: none;
}

.stButton > button[kind="secondary"]:hover {
    background: #1b2b43;
    color: #ffffff;
    border-color: #3c5372;
    box-shadow: none;
}

@media (max-width: 700px) {
    .block-container {
        padding: 0.75rem 1rem 2rem;
    }

    .hero-shell {
        padding: 22px 18px !important;
    }

    .hero-layout {
        align-items: flex-start !important;
        flex-direction: column;
    }

    .hero-status {
        width: 100%;
        text-align: left !important;
    }

    .hero-status > p {
        margin-top: 7px !important;
    }

    div[data-testid="stForm"] {
        padding: 18px 16px;
    }

    h2 {
        font-size: 1.35rem;
    }

    .hero-title {
        font-size: 25px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# ACCOUNT ACCESS
# ==================================================

if "user_id" not in st.session_state:
    st.markdown("## Welcome to AutoGuard")
    st.caption("Sign in, or register with the car name and model you want to track.")

    login_tab, register_tab = st.tabs(["Log in", "Register"])

    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Email", key="login_email")
            login_password = st.text_input(
                "Password", type="password", key="login_password"
            )
            login_submitted = st.form_submit_button("Log in")

        if login_submitted:
            try:
                user = authenticate_user(database, login_email, login_password)
            except PyMongoError as exc:
                st.error(
                    f"Login could not reach MongoDB ({type(exc).__name__}). "
                    "Please try again."
                )
            else:
                if user is None:
                    st.error("Email or password is incorrect.")
                else:
                    st.session_state.pop("login_password", None)
                    st.session_state["user_id"] = str(user["_id"])
                    st.rerun()

    with register_tab:
        with st.form("register_form"):
            register_email = st.text_input("Email", key="register_email")
            register_password = st.text_input(
                "Password (at least 8 characters)",
                type="password",
                key="register_password",
            )
            register_car_name = st.text_input(
                "Car name *", placeholder="For example, Family car"
            )
            register_car_model = st.text_input(
                "Car model *", placeholder="For example, Toyota Corolla"
            )
            register_submitted = st.form_submit_button("Create account")

        if register_submitted:
            try:
                user_id = register_user(
                    database,
                    register_email,
                    register_password,
                    register_car_name,
                    register_car_model,
                )
            except (UserAlreadyExistsError, ValueError) as exc:
                st.error(str(exc))
            except PyMongoError as exc:
                st.error(
                    f"Registration could not be saved to MongoDB "
                    f"({type(exc).__name__}). Please try again."
                )
            else:
                st.session_state.pop("register_password", None)
                st.session_state["user_id"] = str(user_id)
                st.rerun()
    st.stop()

try:
    current_user = database.users.find_one(
        {"_id": ObjectId(st.session_state["user_id"])},
        {"email": 1, "vehicles": 1},
    )
except PyMongoError as exc:
    st.error(
        f"Could not load your account from MongoDB ({type(exc).__name__}). "
        "Please refresh and try again."
    )
    st.stop()

if current_user is None:
    st.session_state.pop("user_id", None)
    st.error("This account is no longer available. Please sign in again.")
    st.stop()

user_id = current_user["_id"]
user_vehicles = current_user.get("vehicles", [])
vehicles_by_id = {str(vehicle["_id"]): vehicle for vehicle in user_vehicles}

with st.sidebar:
    st.caption(f"Signed in as {current_user['email']}")
    if st.button("Log out", key="logout"):
        for key in (
            "user_id",
            "analyzed",
            "assessment_id",
            "login_password",
            "register_password",
        ):
            st.session_state.pop(key, None)
        st.rerun()

    with st.expander("Register another car"):
        with st.form("add_vehicle_form"):
            new_car_name = st.text_input("Car name *", key="new_car_name")
            new_car_model = st.text_input("Car model *", key="new_car_model")
            add_car_submitted = st.form_submit_button("Save car")
        if add_car_submitted:
            try:
                add_vehicle(database, user_id, new_car_name, new_car_model)
            except ValueError as exc:
                st.error(str(exc))
            except PyMongoError as exc:
                st.error(
                    f"Car registration could not be saved to MongoDB "
                    f"({type(exc).__name__})."
                )
            else:
                st.success("Car saved.")
                st.rerun()

if not user_vehicles:
    st.warning("Register a car in the sidebar before starting an assessment.")
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.html("""
<div class="hero-shell" style="position:relative;overflow:hidden;background:linear-gradient(115deg,#111d30 0%,#12243b 58%,#102b35 100%);padding:30px 32px;border-radius:20px;border:1px solid #2a3c56;box-shadow:0 20px 55px rgba(0,0,0,0.24);">
    <div style="position:absolute;right:-44px;top:-95px;width:280px;height:280px;border:1px solid rgba(115,170,255,0.12);border-radius:50%;"></div>
    <div style="position:absolute;right:5px;top:-55px;width:200px;height:200px;border:1px solid rgba(115,170,255,0.10);border-radius:50%;"></div>
    <div class="hero-layout" style="position:relative;display:flex;align-items:center;justify-content:space-between;gap:20px;">
        <div style="display:flex;align-items:center;gap:17px;">
            <div style="display:flex;align-items:center;justify-content:center;width:52px;height:52px;border-radius:15px;background:linear-gradient(145deg,#4f8cff,#20c5b5);color:white;font-size:18px;font-weight:800;letter-spacing:-0.08em;box-shadow:0 8px 20px rgba(55,130,230,0.24);">
                AG
            </div>
            <div>
                <p style="color:#9eb4d1;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.15em;margin:0 0 5px;">
                    Vehicle intelligence
                </p>
                <h1 class="hero-title" style="color:#f7faff;font-size:30px;line-height:1.1;letter-spacing:-0.04em;margin:0;">
                    AutoGuard <span style="color:#7fb1ff;">AI</span>
                </h1>
                <p style="color:#a9bad0;font-size:14px;margin:8px 0 0;">
                    A clearer view of your vehicle's next 30 days.
                </p>
            </div>
        </div>
        <div class="hero-status" style="flex-shrink:0;text-align:right;">
            <span style="display:inline-flex;align-items:center;gap:8px;color:#a7f3d0;background:rgba(16,54,49,0.68);border:1px solid rgba(74,222,128,0.25);padding:9px 13px;border-radius:999px;font-size:12px;font-weight:700;backdrop-filter:blur(8px);">
                <span style="width:7px;height:7px;background:#4ade80;border-radius:50%;box-shadow:0 0 10px #4ade80;"></span>
                Prototype · model loaded
            </span>
            <p style="color:#7890ad;font-size:11px;margin:10px 2px 0;">7 vehicle signals · 30-day horizon</p>
        </div>
    </div>
</div>
""")

st.write("")

# ==================================================
# MAIN WORKSPACE
# CENTRE = USER INPUTS
# RIGHT = SUPPORTING INFORMATION
# ==================================================

centre, right = st.columns([3, 1], gap="large")


# ==================================================
# CENTRE - INPUT FORM
# ==================================================

with centre:
    st.markdown("## Vehicle assessment")
    st.caption("Add the latest readings. We’ll summarize the estimated 30-day failure risk.")

    with st.form("vehicle_analysis_form"):

        selected_vehicle_id = st.selectbox(
            "Registered car",
            options=list(vehicles_by_id),
            format_func=lambda vehicle_id: (
                f"{vehicles_by_id[vehicle_id]['name']} · "
                f"{vehicles_by_id[vehicle_id]['model']}"
            ),
            key="assessment_vehicle_id",
        )
        selected_vehicle = vehicles_by_id[selected_vehicle_id]
        st.caption(
            "The vehicle readings below are optional. If you do not know a value, "
            "leave its default; the model will still use the displayed baseline."
        )

        input_col1, input_col2 = st.columns(2)

        with input_col1:

            st.markdown(
                """
                <div style="display:flex;align-items:center;gap:10px;margin:2px 0 16px;">
                    <span style="display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:9px;background:#1a2e4a;color:#83b4ff;font-size:11px;font-weight:800;">01</span>
                    <span style="color:#eaf1fb;font-size:16px;font-weight:700;">Vehicle profile</span>
                </div>
                """,
                unsafe_allow_html=True
            )

            vehicle_age = st.number_input(
                "Vehicle age (years)",
                min_value=0.0,
                max_value=50.0,
                step=0.5,
                help="Synthetic training range: 0.5–15 years. Estimates outside this range may be less reliable.",
                key="vehicle_age"
            )

            mileage = st.number_input(
                "Total mileage (km)",
                min_value=0,
                max_value=1000000,
                step=1000,
                help="Synthetic training range: 1,000–250,000 km. Estimates outside this range may be less reliable.",
                key="mileage"
            )

            months_since_service = st.number_input(
                "Months since service",
                min_value=0,
                max_value=60,
                help="Synthetic training range: 0–18 months.",
                key="months_since_service"
            )

            previous_repair_history = st.radio(
                "Previous repairs",
                options=[0, 1],
                format_func=lambda x:
                    "No"
                    if x == 0
                    else "Yes",
                horizontal=True,
                help="Select yes if the vehicle has any previous repair history.",
                key="previous_repair_history"
            )

        with input_col2:

            st.markdown(
                """
                <div style="display:flex;align-items:center;gap:10px;margin:2px 0 16px;">
                    <span style="display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:9px;background:#153335;color:#5eead4;font-size:11px;font-weight:800;">02</span>
                    <span style="color:#eaf1fb;font-size:16px;font-weight:700;">Engine & electrical</span>
                </div>
                """,
                unsafe_allow_html=True
            )

            engine_temperature = st.number_input(
                "Engine temperature (°C)",
                min_value=0.0,
                max_value=200.0,
                step=1.0,
                help="Synthetic training range: 65–120 °C.",
                key="engine_temperature"
            )

            battery_voltage = st.number_input(
                "Battery voltage (V)",
                min_value=0.0,
                max_value=20.0,
                step=0.1,
                help="Synthetic training range: 10.5–13.2 V.",
                key="battery_voltage"
            )

            engine_vibration = st.number_input(
                "Engine vibration level",
                min_value=0.0,
                max_value=10.0,
                step=0.1,
                help="Synthetic training range: 0.1–4.0 on the dataset's vibration scale.",
                key="engine_vibration"
            )

        st.write("")

        analyze = st.form_submit_button(
            "Generate risk assessment  →"
        )


# ==================================================
# RIGHT SIDE - SUPPORTING INFORMATION
# ==================================================

with right:
    st.markdown("### Assessment guide")
    st.markdown(
        "<p style='color:#94a3b8;font-size:14px;line-height:1.55;'>Risk bands help interpret the model's estimated probability.</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        """
        <div style="background:linear-gradient(160deg,#111d30,#0e1726);border:1px solid #283951;border-radius:16px;padding:19px;box-shadow:0 12px 30px rgba(0,0,0,0.15);">
            <p style="margin:0 0 15px;font-size:11px;font-weight:800;color:#93a7c0;text-transform:uppercase;letter-spacing:0.1em;">Risk bands</p>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:11px 12px;background:rgba(34,197,94,0.08);border:1px solid rgba(74,222,128,0.12);border-radius:10px;margin-bottom:8px;">
                <span style="display:flex;align-items:center;gap:8px;color:#86efac;font-size:13px;font-weight:650;"><span style="width:7px;height:7px;border-radius:50%;background:#4ade80;"></span>Low</span><span style="color:#b4c1d1;font-size:12px;">0–29%</span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:11px 12px;background:rgba(245,158,11,0.08);border:1px solid rgba(251,191,36,0.12);border-radius:10px;margin-bottom:8px;">
                <span style="display:flex;align-items:center;gap:8px;color:#fcd34d;font-size:13px;font-weight:650;"><span style="width:7px;height:7px;border-radius:50%;background:#fbbf24;"></span>Medium</span><span style="color:#b4c1d1;font-size:12px;">30–59%</span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:11px 12px;background:rgba(239,68,68,0.08);border:1px solid rgba(248,113,113,0.12);border-radius:10px;">
                <span style="display:flex;align-items:center;gap:8px;color:#fca5a5;font-size:13px;font-weight:650;"><span style="width:7px;height:7px;border-radius:50%;background:#f87171;"></span>High</span><span style="color:#b4c1d1;font-size:12px;">60–100%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.write("")
    st.markdown(
        """
        <div style="display:flex;gap:10px;align-items:flex-start;margin:14px 0;padding:13px 14px;border:1px solid rgba(251,191,36,0.18);border-radius:12px;background:rgba(245,158,11,0.06);">
            <span style="color:#fbbf24;font-size:14px;line-height:1.4;">i</span>
            <p style="color:#c1ccda;font-size:12px;line-height:1.55;margin:0;">
                <b style="color:#fcd34d;">Prototype estimate.</b> This model was trained on synthetic data and is not a substitute for a professional inspection.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.write("")
    with st.expander("About the model"):
        st.caption(
            "Random Forest classifier trained on seven vehicle parameters "
            "and configured to estimate failure within 30 days. This prototype "
            "uses synthetic training data and is not a substitute for a mechanic's inspection."
        )


# ==================================================
# PREDICTION LOGIC
# ==================================================

if analyze:

    input_data = pd.DataFrame({
        "Vehicle_Age": [vehicle_age],
        "Total_Mileage": [mileage],
        "Months_Since_Last_Service": [
            months_since_service
        ],
        "Engine_Temperature": [
            engine_temperature
        ],
        "Battery_Voltage": [
            battery_voltage
        ],
        "Engine_Vibration": [
            engine_vibration
        ],
        "Previous_Repair_History": [
            previous_repair_history
        ]
    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    risk_percentage = probability * 100

    if risk_percentage < 30:

        risk_level = "LOW"
        risk_color = "#4ade80"

        recommendation = (
            "Continue regular maintenance "
            "and periodic monitoring."
        )

        risk_message = (
            "Vehicle condition appears relatively healthy."
        )

    elif risk_percentage < 60:

        risk_level = "MEDIUM"
        risk_color = "#fbbf24"

        recommendation = (
            "Consider scheduling a vehicle inspection."
        )

        risk_message = (
            "Elevated failure risk detected."
        )

    else:

        risk_level = "HIGH"
        risk_color = "#f87171"

        recommendation = (
            "A vehicle inspection is strongly recommended."
        )

        risk_message = (
            "High potential failure risk detected."
        )

    vehicle_inputs = {
        "age": vehicle_age,
        "mileage": mileage,
        "service": months_since_service,
        "temperature": engine_temperature,
        "battery": battery_voltage,
        "vibration": engine_vibration,
        "repairs": previous_repair_history,
    }

    try:
        assessment_id = save_assessment(
            database,
            user_id,
            selected_vehicle,
            {
                "prediction": prediction,
                "risk_percentage": risk_percentage,
                "risk_level": risk_level,
                "vehicle_inputs": vehicle_inputs,
            },
        )
    except PyMongoError as exc:
        st.error(
            f"The assessment could not be saved to MongoDB "
            f"({type(exc).__name__}). No saved result is available."
        )
        st.stop()

    # SAVE RESULTS

    st.session_state["analyzed"] = True

    st.session_state["risk_percentage"] = risk_percentage
    st.session_state["risk_level"] = risk_level
    st.session_state["risk_color"] = risk_color
    st.session_state["recommendation"] = recommendation
    st.session_state["risk_message"] = risk_message
    st.session_state["prediction"] = prediction
    st.session_state["assessment_id"] = str(assessment_id)
    st.session_state["vehicle_inputs"] = vehicle_inputs


# ==================================================
# RESULTS - MAIN CENTRE AREA
# ==================================================

if st.session_state.get("analyzed", False):

    risk = st.session_state["risk_percentage"]
    level = st.session_state["risk_level"]
    color = st.session_state["risk_color"]
    recommendation = st.session_state["recommendation"]
    message = st.session_state["risk_message"]
    prediction = st.session_state["prediction"]
    inputs = st.session_state["vehicle_inputs"]

    st.markdown("---")

    result_heading, result_action = st.columns([3, 1], vertical_alignment="center")
    with result_heading:
        st.markdown("## Analysis result")
    with result_action:
        st.button(
            "New assessment",
            key="new_assessment",
            type="secondary",
            on_click=reset_assessment
        )

    result_centre, result_right = st.columns(
        [2, 1],
        gap="large"
    )

    # RISK GAUGE

    with result_centre:

        st.html(f"""
        <div style="
            background:linear-gradient(155deg,#111d30,#0e1726);
            border:1px solid #283951;
            border-top:4px solid {color};
            border-radius:18px;
            padding:28px;
            box-shadow:0 16px 42px rgba(0,0,0,0.2);
        ">
            <p style="color:#9fb0c6;font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.12em;margin:0 0 14px;">
                Estimated failure risk
            </p>
            <div style="display:flex;align-items:end;justify-content:space-between;gap:16px;">
                <h1 style="color:{color};font-size:58px;line-height:0.95;letter-spacing:-0.06em;margin:0;">{risk:.1f}<span style="font-size:30px;letter-spacing:-0.03em;">%</span></h1>
                <span style="color:{color};background:#0a1220;border:1px solid #2a3b54;border-radius:999px;padding:8px 12px;font-size:12px;font-weight:750;">
                    {level} risk
                </span>
            </div>
            <div style="position:relative;height:9px;background:linear-gradient(90deg,#168047 0 30%,#b07b12 30% 60%,#ad3c43 60% 100%);border-radius:999px;margin:28px 0 10px;box-shadow:inset 0 1px 3px rgba(0,0,0,0.35);">
                <span style="position:absolute;left:{risk:.1f}%;top:-5px;width:4px;height:19px;background:#f8fafc;border:1px solid rgba(8,13,24,0.9);border-radius:3px;transform:translateX(-2px);box-shadow:0 0 10px rgba(255,255,255,0.5);"></span>
            </div>
            <div style="display:flex;justify-content:space-between;color:#8da0b8;font-size:11px;font-weight:600;">
                <span>0%</span><span>30%</span><span>60%</span><span>100%</span>
            </div>
            <p style="color:#9aaac0;font-size:13px;line-height:1.6;margin:20px 0 0;padding-top:16px;border-top:1px solid #25334a;">
                Estimated probability of failure within the next 30 days.
            </p>
        </div>
        """)

    # DIAGNOSTIC PANEL

    with result_right:

        st.html(f"""
        <div style="
            background:linear-gradient(155deg,#111d30,#0e1726);
            border:1px solid #283951;
            border-radius:18px;
            padding:24px;
            box-shadow:0 16px 42px rgba(0,0,0,0.2);
        ">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:15px;">
                <span style="width:8px;height:8px;border-radius:50%;background:{color};box-shadow:0 0 12px {color};"></span>
                <p style="color:#9fb0c6;font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.12em;margin:0;">Assessment</p>
            </div>
            <p style="color:#e4ecf7;font-size:15px;line-height:1.65;margin:0 0 22px;">{message}</p>
            <div style="background:rgba(79,140,255,0.08);border:1px solid rgba(79,140,255,0.16);border-radius:12px;padding:15px;">
                <p style="color:#86b4ff;font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:0.11em;margin:0 0 7px;">Recommended next step</p>
                <p style="color:#f1f5f9;font-size:14px;font-weight:600;line-height:1.6;margin:0;">{recommendation}</p>
            </div>
        </div>
        """)


    # VEHICLE METRICS

    st.markdown("## Submitted vehicle readings")

    v1, v2, v3, v4 = st.columns(4)

    v1.metric(
        "Vehicle Age",
        f"{inputs['age']} years"
    )

    v2.metric(
        "Mileage",
        f"{inputs['mileage']:,} km"
    )

    v3.metric(
        "Last Service",
        f"{inputs['service']} months ago"
    )

    v4.metric(
        "Repair History",
        "Yes" if inputs["repairs"] == 1
        else "No"
    )

    e1, e2, e3 = st.columns(3)

    e1.metric(
        "Engine Temperature",
        f"{inputs['temperature']} °C"
    )

    e2.metric(
        "Battery Voltage",
        f"{inputs['battery']} V"
    )

    e3.metric(
        "Engine Vibration",
        f"{inputs['vibration']}"
    )


    # DISCLAIMER

    st.caption(
        "Prototype disclaimer: This model uses synthetic data. "
        "Risk values are experimental estimates, not validated real-world "
        "diagnostics or a substitute for a qualified mechanic."
    )


# ==================================================
# EMPTY RESULTS STATE
# ==================================================

else:
    st.markdown("---")
    st.html("""
    <div style="
        background:radial-gradient(ellipse at 50% 0%,rgba(48,97,163,0.18),transparent 55%),linear-gradient(155deg,#111d30,#0e1726);
        border:1px solid #283951;
        border-radius:18px;
        padding:48px 26px;
        text-align:center;
        box-shadow:0 16px 42px rgba(0,0,0,0.16);
    ">
        <div style="display:flex;align-items:center;justify-content:center;width:46px;height:46px;margin:0 auto 17px;border-radius:14px;background:rgba(79,140,255,0.12);border:1px solid rgba(79,140,255,0.24);color:#83b4ff;font-size:20px;">
            ↗
        </div>
        <p style="color:#83b4ff;font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:0.15em;margin:0 0 9px;">
            Your next step
        </p>
        <h2 style="color:#f1f5f9;margin:0;letter-spacing:-0.035em;">
            Start with your vehicle readings
        </h2>
        <p style="color:#9aaac0;font-size:14px;line-height:1.65;margin:11px auto 0;max-width:560px;">
            Add the latest vehicle and engine details above. AutoGuard will estimate the chance of failure in the next 30 days.
        </p>
    </div>
    """)


# ==================================================
# SAVED PREDICTIONS AND FAILURE OUTCOMES
# ==================================================

st.markdown("---")
st.markdown("## Prediction history & confirmed failures")

try:
    recent_assessments = get_assessments(database, user_id)
    open_assessments = get_open_assessments(database, user_id)
    assessments_by_id = {record["_id"]: record for record in open_assessments}
    assessments_by_id.update(
        {record["_id"]: record for record in recent_assessments}
    )
    saved_assessments = sorted(
        assessments_by_id.values(),
        key=lambda record: record["assessed_at"],
        reverse=True,
    )
    confirmed_failures = get_confirmed_failures(database, user_id)
except PyMongoError as exc:
    st.error(
        f"Prediction history could not be loaded from MongoDB "
        f"({type(exc).__name__})."
    )
    saved_assessments = []
    confirmed_failures = []

failure_summary = summarize_confirmed_failures(confirmed_failures)
summary_columns = st.columns(4)
summary_columns[0].metric(
    "Confirmed failures", failure_summary["confirmed_count"]
)
summary_columns[1].metric(
    "Average repair cost",
    (
        f"{failure_summary['average_repair_cost']:,.2f}"
        if failure_summary["average_repair_cost"] is not None
        else "—"
    ),
)
summary_columns[2].metric(
    "Most common failed component",
    failure_summary["common_component"] or "—",
)
summary_columns[3].metric(
    "Average days to failure",
    (
        f"{failure_summary['average_days_to_failure']:.1f}"
        if failure_summary["average_days_to_failure"] is not None
        else "—"
    ),
)

if not saved_assessments:
    st.caption("Your saved assessments will appear here.")

for assessment in saved_assessments:
    assessment_id = str(assessment["_id"])
    assessed_at = assessment["assessed_at"]
    if assessed_at.tzinfo is None:
        assessed_at = assessed_at.replace(tzinfo=timezone.utc)
    outcome = assessment.get("outcome", {})
    vehicle_label = (
        f"{assessment['vehicle_name']} · {assessment['vehicle_model']}"
    )
    with st.expander(
        f"{vehicle_label} — {assessed_at.strftime('%Y-%m-%d %H:%M UTC')} "
        f"— {assessment['risk_percentage']:.1f}% {assessment['risk_level']} risk"
    ):
        st.caption(
            "Predicted failure within 30 days: "
            + ("Yes" if assessment["prediction"] == 1 else "No")
        )

        if outcome.get("status") == "confirmed":
            st.success(
                f"Failure confirmed: {outcome['component']} "
                f"on {outcome['failure_date'].strftime('%Y-%m-%d')}."
            )
            repair_cost = outcome.get("repair_cost")
            st.write(
                "Repair cost: "
                + (f"{repair_cost:,.2f}" if repair_cost is not None else "Not reported")
            )
            if outcome.get("notes"):
                st.caption(outcome["notes"])
        elif assessment["prediction"] == 1:
            deadline = assessment["update_deadline"]
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)

            if deadline > now and assessed_at >= now - timedelta(days=30):
                st.caption(
                    "If this predicted failure has occurred, confirm it by "
                    f"{deadline.strftime('%Y-%m-%d %H:%M UTC')}."
                )
                default_failure_date = min(now.date(), deadline.date())
                with st.form(f"confirm_failure_{assessment_id}"):
                    failure_date = st.date_input(
                        "Failure date",
                        value=default_failure_date,
                        min_value=assessed_at.date(),
                        max_value=now.date(),
                    )
                    component_choice = st.selectbox(
                        "Failed component",
                        [
                            "Engine",
                            "Battery / electrical",
                            "Transmission",
                            "Brakes",
                            "Cooling system",
                            "Tires / suspension",
                            "Other",
                        ],
                    )
                    other_component = ""
                    if component_choice == "Other":
                        other_component = st.text_input("Describe the component *")
                    include_repair_cost = st.checkbox(
                        "Add repair cost (optional)"
                    )
                    repair_cost = None
                    if include_repair_cost:
                        repair_cost = st.number_input(
                            "Repair cost (use your local currency)",
                            min_value=0.0,
                            step=50.0,
                            format="%.2f",
                        )
                    failure_notes = st.text_area(
                        "Additional details (optional)"
                    )
                    confirm_submitted = st.form_submit_button(
                        "Confirm failure"
                    )

                if confirm_submitted:
                    if component_choice == "Other" and not other_component.strip():
                        st.error("Describe the failed component.")
                    else:
                        component = (
                            f"Other: {other_component.strip()}"
                            if component_choice == "Other"
                            else component_choice
                        )
                        failure_datetime = datetime.combine(
                            failure_date, datetime.min.time(), tzinfo=timezone.utc
                        )
                        try:
                            updated = confirm_failure(
                                database,
                                user_id,
                                assessment_id,
                                failure_datetime,
                                component,
                                repair_cost,
                                failure_notes,
                            )
                        except (ValueError, PyMongoError) as exc:
                            st.error(
                                str(exc)
                                if isinstance(exc, ValueError)
                                else "Failure confirmation could not be saved to MongoDB."
                            )
                        else:
                            if updated:
                                st.success("Failure report saved.")
                                st.rerun()
                            else:
                                st.warning(
                                    "This assessment can no longer be updated. "
                                    "It may have expired or already been confirmed."
                                )
            else:
                st.caption("The 30-day outcome update period has ended.")
        else:
            st.caption(
                "Outcome confirmation is available only for assessments that "
                "predicted a failure."
            )


# ==================================================
# FOOTER
# ==================================================

st.write("")

st.html("""
<div style="
    text-align:center;
    color:#728198;
    font-size:12px;
    padding:18px 15px 8px;
">
AutoGuard AI · Vehicle Failure Risk Prediction
</div>
""")