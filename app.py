
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from textwrap import dedent


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="IPL Insights",
    page_icon="🏏",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================
# LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_model():

    model = joblib.load(
        BASE_DIR / "models/ipl_win_predictor.joblib"
    )

    features = joblib.load(
        BASE_DIR / "models/selected_features.joblib"
    )

    return model, features


model, selected_features = load_model()


# =====================================
# IPL TEAMS
# =====================================

teams = [
    'Chennai Super Kings',
    'Mumbai Indians',
    'Royal Challengers Bengaluru',
    'Kolkata Knight Riders',
    'Rajasthan Royals',
    'Punjab Kings',
    'Delhi Capitals',
    'Sunrisers Hyderabad',
    'Gujarat Titans',
    'Lucknow Super Giants'
]

team_colors = {
    'Chennai Super Kings': '#F9CD05',
    'Mumbai Indians': '#004BA0',
    'Royal Challengers Bengaluru': '#EC1C24',
    'Kolkata Knight Riders': '#7861AA',
    'Rajasthan Royals': '#EA4C89',
    'Punjab Kings': '#DD1F2D',
    'Delhi Capitals': '#2561AE',
    'Sunrisers Hyderabad': '#FF822A',
    'Gujarat Titans': '#4A698D',
    'Lucknow Super Giants': '#00B4D8'
}

team_short = {
    'Chennai Super Kings': 'CSK',
    'Mumbai Indians': 'MI',
    'Royal Challengers Bengaluru': 'RCB',
    'Kolkata Knight Riders': 'KKR',
    'Rajasthan Royals': 'RR',
    'Punjab Kings': 'PBKS',
    'Delhi Capitals': 'DC',
    'Sunrisers Hyderabad': 'SRH',
    'Gujarat Titans': 'GT',
    'Lucknow Super Giants': 'LSG'
}


# =====================================
# AVAILABLE CITIES
# =====================================

encoder = (
    model.named_steps['preprocessor']
    .named_transformers_['categorical']
    .named_steps['encoder']
)

cities = sorted(encoder.categories_[2].tolist())


# =====================================
# CUSTOM UI STYLING
# =====================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    min-height: 48px;
    font-size: 17px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# APPLICATION HEADER
# =====================================

st.title("🏏 IPL INSIGHTS")

st.divider()


# =====================================
# MATCH DETAILS
# =====================================

st.subheader("Match Details")

col1, col2, col3 = st.columns(3)

batting_team = col1.selectbox(
    "Batting Team",
    teams
)

bowling_team = col2.selectbox(
    "Bowling Team",
    [team for team in teams if team != batting_team]
)

city = col3.selectbox(
    "Host City",
    cities
)


# =====================================
# CURRENT MATCH SITUATION
# =====================================

st.subheader("Current Match Situation")

col1, col2, col3 = st.columns(3)

target = col1.number_input(
    "Target",
    min_value=1,
    value=180,
    step=1
)

score = col2.number_input(
    "Current Score",
    min_value=0,
    value=100,
    step=1
)

wickets = col3.number_input(
    "Wickets Lost",
    min_value=0,
    max_value=10,
    value=3,
    step=1
)

col1, col2 = st.columns(2)

overs = col1.number_input(
    "Completed Overs",
    min_value=0,
    max_value=20,
    value=12,
    step=1
)

balls = col2.number_input(
    "Additional Balls",
    min_value=0,
    max_value=5,
    value=0,
    step=1,
    disabled=(overs == 20)
)

if overs == 20:
    balls = 0

balls_completed = overs * 6 + balls


# =====================================
# CALCULATE MATCH STATISTICS
# =====================================

runs_left = max(0, target - score)

balls_left = max(0, 120 - balls_completed)

wickets_left = 10 - wickets

crr = (
    score * 6 / balls_completed
    if balls_completed > 0 else np.nan
)

rrr = (
    runs_left * 6 / balls_left
    if balls_left > 0 else np.nan
)


# =====================================
# DISPLAY MATCH STATISTICS
# =====================================

st.divider()

st.subheader("Match Statistics")

col1, col2, col3 = st.columns(3)

col1.metric("Runs Needed", runs_left)
col2.metric("Balls Remaining", balls_left)
col3.metric("Wickets Remaining", wickets_left)

col1, col2 = st.columns(2)

col1.metric(
    "Current Run Rate",
    f"{crr:.2f}" if pd.notna(crr) else "N/A"
)

col2.metric(
    "Required Run Rate",
    f"{rrr:.2f}" if pd.notna(rrr) else "N/A"
)


# =====================================
# RECENT MATCH MOMENTUM
# =====================================

st.divider()

st.subheader("Recent Match Momentum")

st.caption(
    "Enter runs scored and wickets lost "
    "during the previous 12 and 30 legal balls."
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("#### Last 12 Balls")

    runs_last_12 = st.number_input(
        "Runs Scored in Last 12 Balls",
        min_value=0,
        max_value=score,
        value=score if balls_completed <= 12 else min(16, score),
        disabled=(balls_completed <= 12)
    )

    wickets_last_12 = st.number_input(
        "Wickets Lost in Last 12 Balls",
        min_value=0,
        max_value=wickets,
        value=wickets if balls_completed <= 12 else min(1, wickets),
        disabled=(balls_completed <= 12)
    )

with col2:

    st.markdown("#### Last 30 Balls")

    runs_last_30 = st.number_input(
        "Runs Scored in Last 30 Balls",
        min_value=0,
        max_value=score,
        value=score if balls_completed <= 30 else min(40, score),
        disabled=(balls_completed <= 30)
    )

    wickets_last_30 = st.number_input(
        "Wickets Lost in Last 30 Balls",
        min_value=0,
        max_value=wickets,
        value=wickets if balls_completed <= 30 else min(2, wickets),
        disabled=(balls_completed <= 30)
    )


# Automatically handle early innings

if balls_completed <= 12:
    runs_last_12 = score
    wickets_last_12 = wickets

if balls_completed <= 30:
    runs_last_30 = score
    wickets_last_30 = wickets


# =====================================
# CALCULATE ADVANCED FEATURES
# =====================================

recent_balls_12 = min(balls_completed, 12)

recent_balls_30 = min(balls_completed, 30)

rr_last_12 = (
    runs_last_12 * 6 / recent_balls_12
    if recent_balls_12 > 0 else np.nan
)

rr_last_30 = (
    runs_last_30 * 6 / recent_balls_30
    if recent_balls_30 > 0 else np.nan
)

rr_diff = rrr - crr

if balls_completed < 36:

    match_phase = 0
    phase_name = "Powerplay"

elif balls_completed < 90:

    match_phase = 1
    phase_name = "Middle Overs"

else:

    match_phase = 2
    phase_name = "Death Overs"


col1, col2, col3 = st.columns(3)

col1.metric(
    "Last 12 Balls RR",
    f"{rr_last_12:.2f}" if pd.notna(rr_last_12) else "N/A"
)

col2.metric(
    "Last 30 Balls RR",
    f"{rr_last_30:.2f}" if pd.notna(rr_last_30) else "N/A"
)

col3.metric("Match Phase", phase_name)


# =====================================
# PREDICT WIN PROBABILITY
# =====================================

st.divider()

if st.button("Predict Win Probability", type="primary"):

    # Input validation

    if balls_completed > 120:

        st.error("Maximum allowed overs is 20.")

    elif score >= target:

        st.success(f"{batting_team} has won the match!")

        st.balloons()

    elif wickets == 10 or balls_completed == 120:

        if score == target - 1:

            st.info("The match is tied.")

        else:

            st.success(f"{bowling_team} has won the match!")

    elif runs_last_12 > runs_last_30:

        st.error(
            "Runs scored in the last 12 balls "
            "cannot exceed runs scored in the last 30 balls."
        )

    elif wickets_last_12 > wickets_last_30:

        st.error(
            "Wickets lost in the last 12 balls "
            "cannot exceed wickets lost in the last 30 balls."
        )

    else:

        # Prepare all 17 model features

        input_data = pd.DataFrame([{

            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'city': city,
            'runs_target': target,
            'runs_left': runs_left,
            'balls_left': balls_left,
            'wickets_left': wickets_left,
            'crr': crr,
            'rrr': rrr,
            'runs_last_12': runs_last_12,
            'runs_last_30': runs_last_30,
            'wickets_last_12': wickets_last_12,
            'wickets_last_30': wickets_last_30,
            'rr_last_12': rr_last_12,
            'rr_last_30': rr_last_30,
            'rr_diff': rr_diff,
            'match_phase': match_phase

        }])

        input_data = input_data[selected_features]

        # Generate prediction

        probabilities = model.predict_proba(input_data)[0]

        batting_win = probabilities[1] * 100

        bowling_win = probabilities[0] * 100

        bat_color = team_colors[batting_team]

        bowl_color = team_colors[bowling_team]

        bat_short = team_short[batting_team]

        bowl_short = team_short[bowling_team]


        # =====================================
        # WIN PROBABILITY DISPLAY
        # =====================================

        st.subheader("Win Probability")

        probability_html = dedent(f"""
        <div style="background:#172235;border:1px solid #263449;border-radius:15px;padding:25px;margin:15px 0;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
        <div style="text-align:left;">
        <h2 style="color:{bat_color};margin:0;">{bat_short}</h2>
        <h1 style="color:#FFFFFF;margin:0;">{batting_win:.2f}%</h1>
        </div>
        <div style="color:#94A3B8;font-size:20px;font-weight:bold;">VS</div>
        <div style="text-align:right;">
        <h2 style="color:{bowl_color};margin:0;">{bowl_short}</h2>
        <h1 style="color:#FFFFFF;margin:0;">{bowling_win:.2f}%</h1>
        </div>
        </div>
        <div style="display:flex;height:30px;border-radius:10px;overflow:hidden;margin-top:20px;">
        <div style="width:{batting_win}%;background:{bat_color};"></div>
        <div style="width:{bowling_win}%;background:{bowl_color};"></div>
        </div>
        <p style="text-align:center;color:#94A3B8;margin-top:20px;margin-bottom:0;">
        {bat_short} {score}/{wickets} ({overs}.{balls} overs) | Target: {target}
        </p>
        </div>
        """).strip()

        st.html(probability_html)


        # =====================================
        # PREDICTION SUMMARY
        # =====================================

        st.write(
            f"**{batting_team}** needs "
            f"**{runs_left} runs** from "
            f"**{balls_left} balls** with "
            f"**{wickets_left} wickets remaining.**"
        )

        if abs(batting_win - bowling_win) < 5:

            st.info(
                "The match is closely balanced. "
                "Both teams have similar winning chances."
            )

        elif batting_win > bowling_win:

            st.success(
                f"{batting_team} is currently favoured to win."
            )

        else:

            st.success(
                f"{bowling_team} is currently favoured to win."
            )


# =====================================
# ABOUT THE MODEL
# =====================================

st.divider()

with st.expander("About the Prediction Model"):

    st.markdown("""
    This application uses a Random Forest machine learning
    model trained on historical IPL match situations
    and recent match momentum.

    **Model Information**

    - Algorithm: Random Forest
    - Number of trees: 200
    - Maximum depth: 12
    - Minimum samples per leaf: 10
    - Input features: 17
    - Matches analysed: 1,124
    - Training delivery records: 104,303
    - Testing delivery records: 26,227
    - Test accuracy: 79.97%
    - Log loss: 0.4507
    - Brier score: 0.1451
    - ROC-AUC: 0.8743
    - Dataset period: 2008–2025
    """)

    st.caption(
        "Accuracy is measured at the delivery level. "
        "The model supports standard 20-over second-innings "
        "chases. Rain-adjusted matches and ties were excluded "
        "from prediction model training."
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "IPL Insights | Machine Learning & Cricket Analytics"
)

st.caption(
    "Predictions are statistical estimates, "
    "not guaranteed match outcomes."
)
