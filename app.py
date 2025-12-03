
import streamlit as st
import pandas as pd
import duckdb
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timedelta
import math

DB_PATH = "ks_et_planting_criteria.db"
BASELINE_START = 1981
BASELINE_END = 2010


@lru_cache(maxsize=1)
def get_conn():
    if not Path(DB_PATH).exists():
        return None
    return duckdb.connect(DB_PATH, read_only=True)


def sql_df(query: str, params: tuple = ()):
    conn = get_conn()
    if conn is None:
        return pd.DataFrame()
    return conn.execute(query, params).df()


def doy_to_date(doy: int, year: int = 2001):
    try:
        d = datetime(year, 1, 1) + timedelta(days=int(doy) - 1)
        return d.strftime("%b %d")
    except Exception:
        return "NA"


def doy_to_date_range(doy_low: int, doy_high: int, year: int = 2001):
    return doy_to_date(doy_low, year), doy_to_date(doy_high, year)


def find_nearest_location(lat, lon, loc_df):
    if loc_df.empty:
        return None
    dlat = (loc_df["lat"] - lat) ** 2
    dlon = (loc_df["lon"] - lon) ** 2
    idx = (dlat + dlon).idxmin()
    return loc_df.loc[idx, "location_id"]


st.set_page_config(
    page_title="Kansas Optimal Planting (ET, Frost, Soil Water)",
    layout="wide",
)

st.title("Kansas Optimal Planting Dashboard (ET, frost, soil water – synthetic 1981–2010)")
st.caption(
    "Prototype: Kansas counties, synthetic baseline (1981–2010), FAO-56 ET0, "
    "frost-safe planting, ET rules, and soil water balance indicators."
)

conn = get_conn()
if conn is None:
    st.warning(
        "Database 'ks_et_planting_criteria.db' not found. "
        "Run prep_ks_et_planting_dataset.py first in this folder."
    )

loc_df = sql_df(
    "SELECT location_id, state_name, county_name, lat, lon FROM location_dim ORDER BY county_name"
)
crop_df = sql_df("SELECT crop_id, crop_name FROM crop_dim ORDER BY crop_name")
frost_df = sql_df("SELECT * FROM frost_stats")


st.sidebar.header("Location & Crop Setup")

loc_mode = st.sidebar.radio(
    "How would you like to choose location?",
    ["State & County", "Lat/Lon", "Pick on map (coming soon)"],
    index=0,
)

selected_location_id = None
selected_lat = None
selected_lon = None

if loc_mode == "State & County":
    st.sidebar.markdown("**State**")
    st.sidebar.text_input("State (fixed)", value="Kansas", disabled=True, label_visibility="collapsed")
    if loc_df.empty:
        st.sidebar.error("No Kansas locations in database.")
    else:
        loc_df["county_label"] = loc_df["county_name"] + " (" + loc_df["location_id"] + ")"
        county_label = st.sidebar.selectbox(
            "County (optional)",
            loc_df["county_label"].tolist(),
            index=0,
        )
        row_loc = loc_df.loc[loc_df["county_label"] == county_label].iloc[0]
        selected_location_id = row_loc["location_id"]
        selected_lat = row_loc["lat"]
        selected_lon = row_loc["lon"]
elif loc_mode == "Lat/Lon":
    st.sidebar.markdown("**State**")
    st.sidebar.text_input("State (fixed)", value="Kansas", disabled=True, label_visibility="collapsed")
    lat_in = st.sidebar.number_input("Latitude (°N)", value=39.00, format="%.2f")
    lon_in = st.sidebar.number_input("Longitude (°E)", value=-96.60, format="%.2f")
    selected_lat = lat_in
    selected_lon = lon_in
    if not loc_df.empty:
        nearest_id = find_nearest_location(lat_in, lon_in, loc_df)
        selected_location_id = nearest_id
else:
    st.sidebar.info("Map-based picking will be added later. Using default Riley County.")
    if not loc_df.empty:
        selected_location_id = loc_df["location_id"].iloc[0]
        selected_lat = loc_df["lat"].iloc[0]
        selected_lon = loc_df["lon"].iloc[0]

st.sidebar.markdown("---")
st.sidebar.markdown("**Crop**")
if crop_df.empty:
    st.sidebar.error("No crops in database.")
    selected_crop_id = None
else:
    crop_df["label"] = crop_df["crop_name"] + " [" + crop_df["crop_id"] + "]"
    crop_label = st.sidebar.selectbox("Crop", crop_df["label"].tolist(), index=0)
    selected_crop_id = crop_df.loc[crop_df["label"] == crop_label, "crop_id"].iloc[0]

st.sidebar.markdown("---")
st.sidebar.header("Soil & Water Holding Capacity")
soil_texture = st.sidebar.selectbox(
    "Dominant soil texture",
    ["Sand", "Loamy sand", "Sandy loam", "Loam", "Silt loam", "Clay loam", "Clay"],
    index=3,
)
aw_mm_per_m = st.sidebar.slider(
    "Available water capacity (mm/m)",
    min_value=50,
    max_value=250,
    value=150,
    step=10,
)
root_depth_m = st.sidebar.slider(
    "Effective rooting depth (m)",
    min_value=0.30,
    max_value=2.00,
    value=1.00,
    step=0.10,
)
total_aw_mm = aw_mm_per_m * root_depth_m
st.sidebar.markdown(f"**Total plant-available water:** ~{total_aw_mm:.0f} mm")

st.sidebar.markdown("---")
st.sidebar.header("Climate Data Period")
baseline_label = st.sidebar.selectbox(
    "Baseline period",
    ["1981–2010 (synthetic)", "1991–2020 (would require PRISM/Daymet)"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.header("ET-based Planting Rule")
rule_mode = st.sidebar.radio(
    "Preset rule or custom?",
    ["Preset rule", "Custom rule"],
    index=0,
)

if rule_mode == "Preset rule":
    preset = st.sidebar.selectbox(
        "Preset rule",
        [
            "Weekly P ≥ 0.5 × ET0 (West Africa P3-style)",
            "Weekly P ≥ 0.4 × ET0 (slightly relaxed)",
            "Weekly P ≥ 0.6 × ET0 (stricter)",
        ],
        index=0,
    )
    time_window_days = 7
    p_over_et_threshold = 0.5
    min_years_last5 = 3
    selected_rule_label = f"Preset: {preset}"
else:
    st.sidebar.markdown("**Custom rule builder**")
    time_window_days = st.sidebar.slider(
        "Time window length (days)",
        min_value=7,
        max_value=30,
        value=10,
        step=1,
    )
    p_over_et_threshold = st.sidebar.slider(
        "P threshold as fraction of ETo",
        min_value=0.20,
        max_value=1.50,
        value=0.50,
        step=0.05,
    )
    min_years_last5 = st.sidebar.slider(
        "Minimum years out of last 5 that must meet criteria",
        min_value=2,
        max_value=5,
        value=3,
        step=1,
    )
    selected_rule_label = (
        f"Custom: {time_window_days}-day window, "
        f"P ≥ {p_over_et_threshold:.2f}×ET0, ≥{min_years_last5}/5 years (conceptual)"
    )

st.sidebar.markdown(
    f"""
    **Selected ET rule:**  
    {selected_rule_label}
    """
)

st.sidebar.markdown("---")
st.sidebar.header("Risk Preference")
risk_pref = st.sidebar.radio(
    "Planting strategy",
    ["Risk-averse (later, more reliable)", "Balanced", "Risk-taking (earlier)"],
    index=1,
)

run_button = st.sidebar.button("Compute / refresh")


def get_planting_summary_all(crop_id: str):
    q = (
        "SELECT p.*, l.county_name, l.state_name, l.lat, l.lon "
        "FROM planting_window_crop_summary AS p "
        "JOIN location_dim AS l USING (location_id) "
        "WHERE p.crop_id = ?"
    )
    return sql_df(q, (crop_id,))


def get_planting_summary_one(location_id: str, crop_id: str):
    q = (
        "SELECT p.*, l.county_name, l.state_name, l.lat, l.lon "
        "FROM planting_window_crop_summary AS p "
        "JOIN location_dim AS l USING (location_id) "
        "WHERE p.location_id = ? AND p.crop_id = ? "
        "LIMIT 1"
    )
    df = sql_df(q, (location_id, crop_id))
    if df.empty:
        return None
    return df.iloc[0]


def get_et_prob(location_id: str):
    q = (
        "SELECT week, doy_center, probability, mean_P_week_mm, "
        "mean_ETo_week_mm, mean_P_over_ETo "
        "FROM et_prob_curve_weekly "
        "WHERE location_id = ? AND threshold_type = 'P_ge_0p5_ETo' "
        "ORDER BY doy_center"
    )
    return sql_df(q, (location_id,))


def get_frost_stats(location_id: str):
    if frost_df.empty:
        return None
    sub = frost_df[frost_df["location_id"] == location_id]
    if sub.empty:
        return None
    return sub.iloc[0]


def frost_safe_doy_from_stats(frost_stats_row, risk_pref: str):
    if frost_stats_row is None:
        return math.nan, "no_frost_stats"
    if risk_pref.startswith("Risk-averse"):
        base = frost_stats_row["last_spring_frost_p90"]
        label = "p90 + 7 days"
        offset = 7
    elif risk_pref.startswith("Risk-taking"):
        base = frost_stats_row["last_spring_frost_p10"]
        label = "p10"
        offset = 0
    else:
        base = frost_stats_row["last_spring_frost_p50"]
        label = "p50 + 7 days"
        offset = 7
    if math.isnan(base):
        return math.nan, "no_frost_detected"
    return float(base + offset), label


def soil_water_balance_index(df_et, center_doy, window_days, aw_total_mm, p_over_et_thresh):
    if df_et.empty or math.isnan(center_doy):
        return math.nan, math.nan, False
    half = window_days / 2.0
    low = center_doy - half
    high = center_doy + half
    mask = (df_et["doy_center"] >= low) & (df_et["doy_center"] <= high)
    window = df_et.loc[mask]
    if window.empty:
        return math.nan, math.nan, False
    p_sum = window["mean_P_week_mm"].sum()
    eto_sum = window["mean_ETo_week_mm"].sum()
    if eto_sum <= 0:
        return math.nan, math.nan, False
    ratio = p_sum / eto_sum
    storage_fraction = (p_sum - eto_sum) / aw_total_mm if aw_total_mm > 0 else math.nan
    rule_ok = (ratio >= p_over_et_thresh) and (p_sum >= eto_sum)
    return ratio, storage_fraction, rule_ok


tab1, tab2 = st.tabs(["Kansas map & summary", "County detail & criteria"])


with tab1:
    st.subheader("Kansas counties – optimal planting window by crop (ET-rule baseline)")
    if run_button and selected_crop_id:
        all_df = get_planting_summary_all(selected_crop_id)
        if all_df.empty:
            st.warning("No planting window records for this crop.")
        else:
            all_df["rel_pct"] = all_df["reliability_ET_rule"] * 100.0
            all_df["start_cal"], all_df["end_cal"] = zip(
                *all_df.apply(
                    lambda r: doy_to_date_range(
                        r["opt_plant_doy_low"], r["opt_plant_doy_high"]
                    ),
                    axis=1,
                )
            )
            st.markdown("**Map of Kansas counties (points = county centroids)**")
            map_df = all_df[["lat", "lon", "county_name", "rel_pct"]].copy()
            st.map(map_df, zoom=6)

            st.markdown("**County-level table (ET-rule baseline)**")
            st.dataframe(
                all_df[
                    [
                        "county_name",
                        "opt_plant_doy_low",
                        "opt_plant_doy_high",
                        "start_cal",
                        "end_cal",
                        "rel_pct",
                        "alignment_with_onset_rule",
                        "yield_opt_median_tha",
                    ]
                ].sort_values("county_name")
            )
    else:
        st.info("Select crop and location options, then click 'Compute / refresh'.")


with tab2:
    st.subheader("County detail – ET, frost safety, and soil water balance")
    if run_button and selected_location_id and selected_crop_id:
        row = get_planting_summary_one(selected_location_id, selected_crop_id)
        if row is None:
            st.error("No record found for this county × crop.")
        else:
            start_cal, end_cal = doy_to_date_range(
                row["opt_plant_doy_low"], row["opt_plant_doy_high"]
            )
            center_doy = 0.5 * (row["opt_plant_doy_low"] + row["opt_plant_doy_high"])

            st.markdown(
                f"**County:** {row['county_name']}, {row['state_name']}  "
                f"(lat {row['lat']:.2f}, lon {row['lon']:.2f})"
            )
            st.markdown(f"**Crop:** `{selected_crop_id}`")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Start DOY", int(row["opt_plant_doy_low"]), help=f"≈ {start_cal}")
            with c2:
                st.metric("End DOY", int(row["opt_plant_doy_high"]), help=f"≈ {end_cal}")
            with c3:
                st.metric("Window length (days)", int(row["opt_window_length_days"]))

            st.write(
                "**ET-rule reliability (P ≥ 0.5 × ET0 within window):**",
                f"{row['reliability_ET_rule']*100:.0f} %",
            )
            st.write("**Alignment with onset rule:**", row["alignment_with_onset_rule"])
            st.write("**Optimal median yield (t/ha):**", f"{row['yield_opt_median_tha']:.2f}")

            frost_row = get_frost_stats(selected_location_id)
            frost_safe_doy, frost_label = frost_safe_doy_from_stats(frost_row, risk_pref)
            frost_safe_date = doy_to_date(frost_safe_doy) if not math.isnan(frost_safe_doy) else "NA"

            if not math.isnan(frost_safe_doy):
                if row["opt_plant_doy_low"] >= frost_safe_doy:
                    frost_message = "✅ Optimal window is frost-safe for the selected risk preference."
                elif row["opt_plant_doy_high"] < frost_safe_doy:
                    frost_message = "⚠️ Optimal window is **earlier** than frost-safe date – high frost risk."
                else:
                    frost_message = "⚠️ Optimal window **overlaps** frost-safe date – partial frost risk."
            else:
                frost_message = "No frost events detected in synthetic baseline (or stats not available)."

            st.markdown("### Frost-safe planting indicator")
            if not math.isnan(frost_safe_doy):
                st.write(
                    f"- Frost-safe DOY ({frost_label}): **{frost_safe_doy:.0f}** "
                    f"(≈ {frost_safe_date})"
                )
            else:
                st.write("- Frost-safe DOY: not available")
            st.write(frost_message)

            df_et = get_et_prob(selected_location_id)
            st.markdown("### Soil water balance indicator (around optimal window)")
            if df_et.empty:
                st.warning("No ET/P curves for this county.")
            else:
                ratio, storage_frac, rule_ok = soil_water_balance_index(
                    df_et, center_doy, time_window_days, total_aw_mm, p_over_et_threshold
                )
                if math.isnan(ratio):
                    st.write("Could not compute soil water balance index for this window.")
                else:
                    st.write(
                        f"- Time window: **{time_window_days} days** around window center "
                        f"(DOY ≈ {center_doy:.0f}, {doy_to_date(center_doy)})"
                    )
                    st.write(
                        f"- Integrated P/ET0 over window: **{ratio:.2f}** "
                        f"(threshold = {p_over_et_threshold:.2f})"
                    )
                    if not math.isnan(storage_frac):
                        st.write(
                            f"- Net water relative to soil storage: {storage_frac*100:.0f}% "
                            "of total plant-available water"
                        )
                    if rule_ok:
                        st.success(
                            "Soil water balance rule satisfied: P ≥ ET0 over window "
                            "and P/ET0 ≥ threshold."
                        )
                    else:
                        st.warning(
                            "Soil water balance rule not fully satisfied "
                            f"for the selected ET threshold ({p_over_et_threshold:.2f})."
                        )

                st.markdown("### ET-based curves (baseline synthetic 1981–2010)")
                st.markdown("**Weekly P ≥ 0.5 × ET0 probability**")
                st.line_chart(df_et.set_index("doy_center")["probability"])

                st.markdown("**Mean weekly precipitation and ET0 (mm/week)**")
                st.line_chart(
                    df_et.set_index("doy_center")[["mean_P_week_mm", "mean_ETo_week_mm"]]
                )

                st.markdown("**Mean weekly P/ET0 ratio**")
                st.line_chart(df_et.set_index("doy_center")["mean_P_over_ETo"])
    else:
        st.info("Select crop, location, criteria and click 'Compute / refresh'.")
