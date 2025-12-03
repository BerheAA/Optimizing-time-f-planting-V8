
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

from et0_fao56 import compute_et0_daily
from yield_model import simulate_yield_for_location_crop

BASELINE_START_YEAR = 1981
BASELINE_END_YEAR = 2010


def build_location_dim():
    data = [
        {"location_id": "20061", "fips_state": "20", "fips_county": "061",
         "state_name": "Kansas", "county_name": "Riley",
         "lat": 39.25, "lon": -96.60, "elevation_m": 320.0,
         "climate_region": "Central"},
        {"location_id": "20015", "fips_state": "20", "fips_county": "015",
         "state_name": "Kansas", "county_name": "Butler",
         "lat": 37.75, "lon": -96.85, "elevation_m": 400.0,
         "climate_region": "Central"},
        {"location_id": "20079", "fips_state": "20", "fips_county": "079",
         "state_name": "Kansas", "county_name": "Harvey",
         "lat": 38.05, "lon": -97.35, "elevation_m": 440.0,
         "climate_region": "Central"},
        {"location_id": "20035", "fips_state": "20", "fips_county": "035",
         "state_name": "Kansas", "county_name": "Cowley",
         "lat": 37.25, "lon": -96.90, "elevation_m": 360.0,
         "climate_region": "SE"},
        {"location_id": "20055", "fips_state": "20", "fips_county": "055",
         "state_name": "Kansas", "county_name": "Finney",
         "lat": 38.00, "lon": -100.75, "elevation_m": 870.0,
         "climate_region": "SW"},
        {"location_id": "20057", "fips_state": "20", "fips_county": "057",
         "state_name": "Kansas", "county_name": "Ford",
         "lat": 37.70, "lon": -99.90, "elevation_m": 780.0,
         "climate_region": "SW"},
        {"location_id": "20193", "fips_state": "20", "fips_county": "193",
         "state_name": "Kansas", "county_name": "Thomas",
         "lat": 39.40, "lon": -101.05, "elevation_m": 915.0,
         "climate_region": "NW"},
        {"location_id": "20143", "fips_state": "20", "fips_county": "143",
         "state_name": "Kansas", "county_name": "Ottawa",
         "lat": 39.15, "lon": -97.70, "elevation_m": 440.0,
         "climate_region": "NC"},
        {"location_id": "20161", "fips_state": "20", "fips_county": "161",
         "state_name": "Kansas", "county_name": "Riley (North)",
         "lat": 39.35, "lon": -96.85, "elevation_m": 340.0,
         "climate_region": "Central"},
        {"location_id": "20021", "fips_state": "20", "fips_county": "021",
         "state_name": "Kansas", "county_name": "Cherokee",
         "lat": 37.17, "lon": -94.85, "elevation_m": 280.0,
         "climate_region": "SE"},
    ]
    return pd.DataFrame(data)


def build_crop_dim():
    data = [
        {"crop_id": "maize", "crop_name": "Corn (grain)",
         "crop_group": "cereal", "water_stress_sensitivity": "high",
         "default_onset_rule": "P3", "typical_maturity_days": 120,
         "model_system": "toy", "optimum_planting_doy": 120,
         "peak_yield_tha": 10.0},
        {"crop_id": "sorghum", "crop_name": "Sorghum",
         "crop_group": "cereal", "water_stress_sensitivity": "low",
         "default_onset_rule": "P1", "typical_maturity_days": 110,
         "model_system": "toy", "optimum_planting_doy": 130,
         "peak_yield_tha": 7.0},
        {"crop_id": "soybean", "crop_name": "Soybean",
         "crop_group": "legume", "water_stress_sensitivity": "medium",
         "default_onset_rule": "P2", "typical_maturity_days": 115,
         "model_system": "toy", "optimum_planting_doy": 135,
         "peak_yield_tha": 3.5},
    ]
    return pd.DataFrame(data)


def synthetic_daily_climate(loc):
    years = np.arange(BASELINE_START_YEAR, BASELINE_END_YEAR + 1)
    rows = []
    lat = loc["lat"]
    elev = loc["elevation_m"]
    region = loc["climate_region"]

    for year in years:
        for doy in range(1, 366):
            tmean = 14 + 11 * np.sin(2 * np.pi * (doy - 80) / 365)
            if region in ["SW", "NW"]:
                tmean += 1.5
            elif region in ["SE"]:
                tmean += 0.5

            tmin = tmean - 6
            tmax = tmean + 6

            rh = 60 + 18 * np.cos(2 * np.pi * (doy - 190) / 365)
            if region in ["SW", "NW"]:
                rh -= 8
            elif region in ["SE"]:
                rh += 5

            rs = 16 + 4 * np.sin(2 * np.pi * (doy - 100) / 365)
            if region in ["SW", "NW"]:
                rs += 1.5
            rs = max(rs, 5)

            u2 = 2.5

            if region == "SW":
                if 95 <= doy <= 240:
                    P = np.random.gamma(shape=0.7, scale=3.5)
                else:
                    P = np.random.gamma(shape=0.3, scale=1.8)
            elif region == "NW":
                if 95 <= doy <= 240:
                    P = np.random.gamma(shape=0.6, scale=3.0)
                else:
                    P = np.random.gamma(shape=0.3, scale=1.6)
            elif region == "SE":
                if 80 <= doy <= 260:
                    P = np.random.gamma(shape=1.0, scale=4.0)
                else:
                    P = np.random.gamma(shape=0.6, scale=2.5)
            else:
                if 90 <= doy <= 250:
                    P = np.random.gamma(shape=0.9, scale=3.8)
                else:
                    P = np.random.gamma(shape=0.5, scale=2.0)

            rows.append(
                {
                    "date": pd.Timestamp(year=year, month=1, day=1)
                    + pd.Timedelta(days=doy - 1),
                    "P_mm": P,
                    "tmin_C": tmin,
                    "tmax_C": tmax,
                    "rh_mean_pct": rh,
                    "rs_MJ_m2": rs,
                    "u2_m_s": u2,
                    "lat_deg": lat,
                    "elevation_m": elev,
                }
            )

    return pd.DataFrame(rows)


def compute_weekly_P_ETo(daily_df):
    df = compute_et0_daily(daily_df)
    df["year"] = df["date"].dt.year
    df["week"] = df["date"].dt.isocalendar().week

    weekly = (
        df.groupby(["year", "week"], as_index=False)
        .agg(
            P_week_mm=("P_mm", "sum"),
            ETo_week_mm=("ETo_mm", "sum"),
            doy_center=("date", lambda x: int(x.iloc[len(x) // 2].dayofyear)),
        )
    )
    weekly["P_over_ETo"] = weekly["P_week_mm"] / weekly["ETo_week_mm"].replace(0, np.nan)
    return weekly, df


def derive_frost_stats(daily_df):
    if daily_df.empty:
        return None
    df = daily_df.copy()
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear

    frost_doys = []
    for yr, sub in df.groupby("year"):
        spring = sub[sub["doy"] <= 200]
        frosty = spring[spring["tmin_C"] <= 0.0]
        if frosty.empty:
            continue
        last_doy = int(frosty["doy"].max())
        frost_doys.append(last_doy)

    if not frost_doys:
        return {
            "last_spring_frost_p10": np.nan,
            "last_spring_frost_p50": np.nan,
            "last_spring_frost_p90": np.nan,
        }

    arr = np.array(frost_doys)
    return {
        "last_spring_frost_p10": float(np.percentile(arr, 10)),
        "last_spring_frost_p50": float(np.percentile(arr, 50)),
        "last_spring_frost_p90": float(np.percentile(arr, 90)),
    }


def derive_onset_LGP(weekly_df, p_thresholds=None):
    df = weekly_df.copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    baseline_start_year = int(df["year"].min())
    baseline_end_year = int(df["year"].max())

    df["meets_condition"] = df["P_week_mm"] >= 0.5 * df["ETo_week_mm"]

    weekly_stats = (
        df.groupby("week", as_index=False)
        .agg(
            probability=("meets_condition", "mean"),
            doy_center=("doy_center", "median"),
            years_used=("year", "nunique"),
            mean_P_week_mm=("P_week_mm", "mean"),
            mean_ETo_week_mm=("ETo_week_mm", "mean"),
        )
        .sort_values("week")
    )
    weekly_stats["mean_P_over_ETo"] = (
        weekly_stats["mean_P_week_mm"] / weekly_stats["mean_ETo_week_mm"].replace(0, np.nan)
    )

    if p_thresholds is None:
        p_thresholds = {"P1": 1.0 / 3.0, "P2": 0.5, "P3": 0.75}

    rows = []
    for onset_rule, p_thresh in p_thresholds.items():
        psub = weekly_stats.copy()
        meets = psub["probability"] >= p_thresh
        if not meets.any():
            rows.append(
                {
                    "onset_rule": onset_rule,
                    "onset_week": np.nan,
                    "onset_doy": np.nan,
                    "cessation_week": np.nan,
                    "cessation_doy": np.nan,
                    "lgp_days": np.nan,
                    "prob_meet_criteria_onset": 0.0,
                    "baseline_start_year": baseline_start_year,
                    "baseline_end_year": baseline_end_year,
                }
            )
            continue

        onset_idx = meets.idxmax()
        onset_week = int(psub.loc[onset_idx, "week"])
        onset_doy = float(psub.loc[onset_idx, "doy_center"])

        reversed_meets = meets.iloc[::-1]
        cess_idx = reversed_meets.idxmax()
        cessation_week = int(psub.loc[cess_idx, "week"])
        cessation_doy = float(psub.loc[cess_idx, "doy_center"])

        lgp_days = cessation_doy - onset_doy
        prob_onset = float(psub.loc[onset_idx, "probability"])

        rows.append(
            {
                "onset_rule": onset_rule,
                "onset_week": onset_week,
                "onset_doy": onset_doy,
                "cessation_week": cessation_week,
                "cessation_doy": cessation_doy,
                "lgp_days": lgp_days,
                "prob_meet_criteria_onset": prob_onset,
                "baseline_start_year": baseline_start_year,
                "baseline_end_year": baseline_end_year,
            }
        )

    onset_df = pd.DataFrame(rows)
    return onset_df, weekly_stats


def compute_planting_windows_and_yield_for_location_crop(
    weekly,
    onset_df,
    crop_row,
    scenario_id="historical_1981_2010",
    planting_doy_min=60,
    planting_doy_max=240,
):
    import pandas as pd

    default_onset_rule = crop_row.get("default_onset_rule", "P3")

    onset_match = onset_df[onset_df["onset_rule"] == default_onset_rule]
    if onset_match.empty:
        onset_doy = np.nan
    else:
        onset_val = onset_match.iloc[0]["onset_doy"]
        onset_doy = float(onset_val) if pd.notnull(onset_val) else np.nan

    years = sorted(weekly["year"].unique())
    planting_doys = np.arange(planting_doy_min, planting_doy_max + 1)

    yld_rows = []
    for doy in planting_doys:
        y_arr = simulate_yield_for_location_crop(doy, years, crop_row)
        yld_rows.append(
            {
                "planting_doy": int(doy),
                "yield_median_tha": float(np.median(y_arr)),
                "yield_mean_tha": float(np.mean(y_arr)),
                "yield_p10_tha": float(np.percentile(y_arr, 10)),
                "yield_p90_tha": float(np.percentile(y_arr, 90)),
                "n_years": int(len(y_arr)),
                "scenario_id": scenario_id,
            }
        )

    yld_dist_df = pd.DataFrame(yld_rows)
    if yld_dist_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    idx_best = yld_dist_df["yield_median_tha"].idxmax()
    opt_plant_doy = int(yld_dist_df.loc[idx_best, "planting_doy"])
    yield_opt_median = float(yld_dist_df.loc[idx_best, "yield_median_tha"])

    plateau_mask = yld_dist_df["yield_median_tha"] >= 0.95 * yield_opt_median
    plateau_doys = yld_dist_df.loc[plateau_mask, "planting_doy"].values
    opt_plant_doy_low = int(plateau_doys.min())
    opt_plant_doy_high = int(plateau_doys.max())
    opt_window_length_days = opt_plant_doy_high - opt_plant_doy_low + 1

    weekly_copy = weekly.copy()
    weekly_copy["meets_condition"] = weekly_copy["P_week_mm"] >= 0.5 * weekly_copy["ETo_week_mm"]
    prob_table = (
        weekly_copy.groupby("week", as_index=False)
        .agg(
            probability=("meets_condition", "mean"),
            doy_center=("doy_center", "median"),
        )
    )

    in_window = (prob_table["doy_center"] >= opt_plant_doy_low) & (
        prob_table["doy_center"] <= opt_plant_doy_high
    )
    if in_window.any():
        reliability_ET_rule = float(prob_table.loc[in_window, "probability"].mean())
    else:
        reliability_ET_rule = np.nan

    if np.isnan(onset_doy):
        alignment_with_onset_rule = "no_onset_detected"
    else:
        window_center = 0.5 * (opt_plant_doy_low + opt_plant_doy_high)
        diff = window_center - onset_doy
        if abs(diff) <= 7:
            alignment_with_onset_rule = f"matches_{default_onset_rule}"
        elif diff > 7:
            alignment_with_onset_rule = "after_onset"
        else:
            alignment_with_onset_rule = "before_onset"

    planting_window_row = {
        "scenario_id": scenario_id,
        "planting_rule_used": default_onset_rule,
        "opt_plant_doy": opt_plant_doy,
        "opt_plant_doy_low": opt_plant_doy_low,
        "opt_plant_doy_high": opt_plant_doy_high,
        "opt_window_length_days": opt_window_length_days,
        "reliability_ET_rule": reliability_ET_rule,
        "alignment_with_onset_rule": alignment_with_onset_rule,
        "yield_opt_median_tha": yield_opt_median,
        "yield_opt_mean_tha": float(yld_dist_df["yield_mean_tha"].max()),
        "yield_opt_sd_tha": float(yld_dist_df["yield_median_tha"].std()),
    }

    planting_window_df = pd.DataFrame([planting_window_row])
    return planting_window_df, yld_dist_df


def main():
    db_path = Path("ks_et_planting_criteria.db")
    if db_path.exists():
        db_path.unlink()

    conn = duckdb.connect(str(db_path))

    location_dim = build_location_dim()
    crop_dim = build_crop_dim()

    conn.register("location_dim_df", location_dim)
    conn.execute("CREATE TABLE location_dim AS SELECT * FROM location_dim_df")

    conn.register("crop_dim_df", crop_dim)
    conn.execute("CREATE TABLE crop_dim AS SELECT * FROM crop_dim_df")

    et_prob_rows = []
    onset_rows = []
    planting_window_rows = []
    planting_date_yield_rows = []
    frost_rows = []

    for _, loc in location_dim.iterrows():
        location_id = loc["location_id"]
        print(f"Processing location {location_id} ({loc['county_name']}, {loc['state_name']})")

        daily_clim = synthetic_daily_climate(loc)
        weekly, daily_with_et = compute_weekly_P_ETo(daily_clim)

        frost_stats = derive_frost_stats(daily_clim)
        frost_stats["location_id"] = location_id
        frost_rows.append(frost_stats)

        onset_df, weekly_stats = derive_onset_LGP(weekly)
        onset_df["location_id"] = location_id
        onset_rows.append(onset_df)

        weekly_stats["threshold_type"] = "P_ge_0p5_ETo"
        weekly_stats["location_id"] = location_id
        weekly_stats["baseline_start_year"] = BASELINE_START_YEAR
        weekly_stats["baseline_end_year"] = BASELINE_END_YEAR
        et_prob_rows.append(weekly_stats)

        for _, crop_row in crop_dim.iterrows():
            pw_df, yld_df = compute_planting_windows_and_yield_for_location_crop(
                weekly, onset_df, crop_row
            )
            if not pw_df.empty:
                pw_df["location_id"] = location_id
                pw_df["crop_id"] = crop_row["crop_id"]
                planting_window_rows.append(pw_df)

            if not yld_df.empty:
                yld_df["location_id"] = location_id
                yld_df["crop_id"] = crop_row["crop_id"]
                planting_date_yield_rows.append(yld_df)

    et_prob_curve_weekly = pd.concat(et_prob_rows, ignore_index=True)
    onset_lgp_summary = pd.concat(onset_rows, ignore_index=True)
    planting_window_crop_summary = pd.concat(planting_window_rows, ignore_index=True)
    planting_date_yield_distribution = pd.concat(planting_date_yield_rows, ignore_index=True)
    frost_stats_df = pd.DataFrame(frost_rows)

    conn.register("et_prob_df", et_prob_curve_weekly)
    conn.execute("CREATE TABLE et_prob_curve_weekly AS SELECT * FROM et_prob_df")

    conn.register("onset_df", onset_lgp_summary)
    conn.execute("CREATE TABLE onset_lgp_summary AS SELECT * FROM onset_df")

    conn.register("pw_df", planting_window_crop_summary)
    conn.execute("CREATE TABLE planting_window_crop_summary AS SELECT * FROM pw_df")

    conn.register("yld_df", planting_date_yield_distribution)
    conn.execute("CREATE TABLE planting_date_yield_distribution AS SELECT * FROM yld_df")

    conn.register("frost_df", frost_stats_df)
    conn.execute("CREATE TABLE frost_stats AS SELECT * FROM frost_df")

    conn.close()
    print("Finished building ks_et_planting_criteria.db (Kansas counties, synthetic 1981–2010, frost stats).")


if __name__ == "__main__":
    main()
