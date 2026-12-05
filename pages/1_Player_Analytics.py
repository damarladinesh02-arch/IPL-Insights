
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="IPL Insights - Player Analytics",
    page_icon="🏏",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent


# =====================================
# CUSTOM STYLING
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

[data-baseweb="tab"] {
    font-size: 16px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# LOAD PLAYER DATA
# =====================================

@st.cache_data
def load_player_data():

    batting = pd.read_csv(
        BASE_DIR / "data/daily_batting.csv",
        parse_dates=['date']
    )

    bowling = pd.read_csv(
        BASE_DIR / "data/daily_bowling.csv",
        parse_dates=['date']
    )

    recent_bat = pd.read_csv(
        BASE_DIR / "data/recent_batting.csv",
        parse_dates=['date']
    )

    recent_bowl = pd.read_csv(
        BASE_DIR / "data/recent_bowling.csv",
        parse_dates=['date']
    )

    return batting, bowling, recent_bat, recent_bowl


batting, bowling, recent_bat, recent_bowl = load_player_data()


# =====================================
# HELPER FUNCTION
# =====================================

def format_stat(value, suffix=""):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}{suffix}"


# =====================================
# PAGE HEADER
# =====================================

st.title("🏏 IPL INSIGHTS")

st.markdown("### Player Analytics Dashboard")

st.caption(
    "Explore career performance, recent form "
    "and historical IPL player statistics."
)

players = sorted(
    set(batting['batter'].dropna()) |
    set(bowling['bowler'].dropna())
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Players", len(players))
col2.metric("Batsmen", batting['batter'].nunique())
col3.metric("Bowlers", bowling['bowler'].nunique())

st.divider()


# =====================================
# PLAYER SELECTION
# =====================================

selected_player = st.selectbox(
    "Search and Select Player",
    players,
    index=players.index('V Kohli')
    if 'V Kohli' in players else 0
)

player_batting = batting[
    batting['batter'] == selected_player
].sort_values('date')

player_bowling = bowling[
    bowling['bowler'] == selected_player
].sort_values('date')

player_recent_bat = recent_bat[
    recent_bat['batter'] == selected_player
].sort_values('date')

player_recent_bowl = recent_bowl[
    recent_bowl['bowler'] == selected_player
].sort_values('date')


# =====================================
# PLAYER PROFILE
# =====================================

st.header(selected_player)

appearance_dates = pd.concat([
    player_batting['date'],
    player_bowling['date']
]).dropna()

if not appearance_dates.empty:

    first_year = appearance_dates.min().year
    last_year = appearance_dates.max().year

    st.caption(
        f"Recorded IPL career: {first_year} - {last_year}"
    )

st.divider()

bat_tab, bowl_tab = st.tabs([
    "🏏 Batting Analytics",
    "🎯 Bowling Analytics"
])


# =====================================
# BATTING ANALYTICS
# =====================================

with bat_tab:

    if player_batting.empty:

        st.info("No batting records available.")

    else:

        runs = player_batting['runs'].sum()
        balls = player_batting['balls'].sum()
        dismissals = player_batting['dismissals'].sum()
        boundaries = player_batting['boundaries'].sum()

        average = (
            runs / dismissals
            if dismissals > 0 else np.nan
        )

        strike_rate = (
            runs * 100 / balls
            if balls > 0 else np.nan
        )

        boundary_pct = (
            boundaries * 100 / balls
            if balls > 0 else np.nan
        )

        st.subheader("Career Batting Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Career Runs", f"{int(runs):,}")
        col2.metric("Balls Faced", f"{int(balls):,}")
        col3.metric("Batting Average", format_stat(average))

        col1, col2, col3 = st.columns(3)

        col1.metric("Strike Rate", format_stat(strike_rate))
        col2.metric("Boundaries", f"{int(boundaries):,}")
        col3.metric("Dismissals", int(dismissals))

        st.metric(
            "Boundary Percentage",
            format_stat(boundary_pct, "%")
        )

        st.divider()


        # Career runs progression

        st.subheader("Career Runs Progression")

        st.line_chart(
            player_batting.set_index('date')['career_runs'],
            color="#38BDF8"
        )


        # Season-wise batting performance

        st.subheader("Season-wise Runs")

        season_batting = player_batting.copy()

        season_batting['Season'] = (
            season_batting['date'].dt.year.astype(str)
        )

        season_runs = (
            season_batting.groupby('Season')['runs']
            .sum()
        )

        st.bar_chart(
            season_runs,
            color="#38BDF8"
        )

        st.divider()


        # Recent batting form

        st.subheader("Recent Batting Form")

        st.caption(
            "Performance across up to five latest batting dates."
        )

        if not player_recent_bat.empty:

            latest = player_recent_bat.iloc[-1]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recent Runs",
                int(latest['recent_runs'])
            )

            col2.metric(
                "Recent Average",
                format_stat(latest['recent_avg'])
            )

            col3.metric(
                "Recent Strike Rate",
                format_stat(latest['recent_sr'])
            )

            st.metric(
                "Recent Boundary Percentage",
                format_stat(
                    latest['recent_boundary_pct'], "%"
                )
            )


        # Last five batting dates

        st.subheader("Latest Batting Performances")

        last_five = player_batting.tail(5).copy()

        last_five['Match Date'] = (
            last_five['date'].dt.strftime('%d %b %Y')
        )

        st.bar_chart(
            last_five.set_index('Match Date')['runs'],
            color="#22C55E"
        )

        batting_table = last_five[[
            'Match Date',
            'runs',
            'balls',
            'boundaries',
            'dismissals'
        ]].rename(columns={
            'runs': 'Runs',
            'balls': 'Balls',
            'boundaries': 'Boundaries',
            'dismissals': 'Dismissals'
        })

        st.dataframe(
            batting_table.iloc[::-1],
            hide_index=True
        )


# =====================================
# BOWLING ANALYTICS
# =====================================

with bowl_tab:

    if player_bowling.empty:

        st.info("No bowling records available.")

    else:

        runs = player_bowling['runs_conceded'].sum()
        balls = player_bowling['balls_bowled'].sum()
        wickets = player_bowling['wickets'].sum()
        dots = player_bowling['dot_balls'].sum()

        economy = (
            runs * 6 / balls
            if balls > 0 else np.nan
        )

        average = (
            runs / wickets
            if wickets > 0 else np.nan
        )

        strike_rate = (
            balls / wickets
            if wickets > 0 else np.nan
        )

        dot_pct = (
            dots * 100 / balls
            if balls > 0 else np.nan
        )

        st.subheader("Career Bowling Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Career Wickets", int(wickets))
        col2.metric("Balls Bowled", f"{int(balls):,}")
        col3.metric("Runs Conceded", f"{int(runs):,}")

        col1, col2, col3 = st.columns(3)

        col1.metric("Economy Rate", format_stat(economy))
        col2.metric("Bowling Average", format_stat(average))
        col3.metric("Bowling Strike Rate", format_stat(strike_rate))

        st.metric(
            "Dot Ball Percentage",
            format_stat(dot_pct, "%")
        )

        st.divider()


        # Career wickets progression

        st.subheader("Career Wickets Progression")

        st.line_chart(
            player_bowling.set_index('date')['career_wickets'],
            color="#38BDF8"
        )


        # Season-wise bowling performance

        st.subheader("Season-wise Wickets")

        season_bowling = player_bowling.copy()

        season_bowling['Season'] = (
            season_bowling['date'].dt.year.astype(str)
        )

        season_wickets = (
            season_bowling.groupby('Season')['wickets']
            .sum()
        )

        st.bar_chart(
            season_wickets,
            color="#38BDF8"
        )

        st.divider()


        # Recent bowling form

        st.subheader("Recent Bowling Form")

        st.caption(
            "Performance across up to five latest bowling dates."
        )

        if not player_recent_bowl.empty:

            latest = player_recent_bowl.iloc[-1]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recent Wickets",
                int(latest['recent_wickets'])
            )

            col2.metric(
                "Recent Economy",
                format_stat(latest['recent_economy'])
            )

            col3.metric(
                "Recent Bowling Average",
                format_stat(latest['recent_avg'])
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Recent Bowling Strike Rate",
                format_stat(latest['recent_sr'])
            )

            col2.metric(
                "Recent Dot Ball Percentage",
                format_stat(
                    latest['recent_dot_ball_pct'], "%"
                )
            )


        # Last five bowling dates

        st.subheader("Latest Bowling Performances")

        last_five = player_bowling.tail(5).copy()

        last_five['Match Date'] = (
            last_five['date'].dt.strftime('%d %b %Y')
        )

        st.bar_chart(
            last_five.set_index('Match Date')['wickets'],
            color="#22C55E"
        )

        bowling_table = last_five[[
            'Match Date',
            'runs_conceded',
            'balls_bowled',
            'wickets',
            'dot_balls'
        ]].rename(columns={
            'runs_conceded': 'Runs Conceded',
            'balls_bowled': 'Balls Bowled',
            'wickets': 'Wickets',
            'dot_balls': 'Dot Balls'
        })

        st.dataframe(
            bowling_table.iloc[::-1],
            hide_index=True
        )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "IPL Insights | Machine Learning & Cricket Analytics"
)

latest_date = max(
    batting['date'].max(),
    bowling['date'].max()
)

st.caption(
    f"Dataset updated through "
    f"{latest_date.strftime('%d %B %Y')}. "
    "Statistics are based on available historical records, "
    "not live IPL data."
)
