
import numpy as np

def fao56_et0_daily(
    tmin_C,
    tmax_C,
    rh_mean_pct,
    rs_MJ_m2,
    u2_m_s,
    elevation_m,
    lat_deg,
    doy,
):
    """Compute daily reference ET0 (mm/day) using FAO-56 Penman–Monteith."""

    tmin = np.asarray(tmin_C, dtype="float64")
    tmax = np.asarray(tmax_C, dtype="float64")
    rh_mean = np.asarray(rh_mean_pct, dtype="float64")
    rs = np.asarray(rs_MJ_m2, dtype="float64")
    u2 = np.asarray(u2_m_s, dtype="float64")
    z = np.asarray(elevation_m, dtype="float64")
    lat = np.asarray(lat_deg, dtype="float64") * np.pi / 180.0
    J = np.asarray(doy, dtype="float64")

    tmean = (tmin + tmax) / 2.0

    def esat(T):
        return 0.6108 * np.exp(17.27 * T / (T + 237.3))

    es_tmax = esat(tmax)
    es_tmin = esat(tmin)
    es = (es_tmax + es_tmin) / 2.0

    ea = es * (rh_mean / 100.0)

    delta = 4098 * (0.6108 * np.exp(17.27 * tmean / (tmean + 237.3))) / (tmean + 237.3) ** 2

    P = 101.3 * ((293.0 - 0.0065 * z) / 293.0) ** 5.26

    gamma = 0.000665 * P

    dr = 1 + 0.033 * np.cos(2 * np.pi * J / 365.0)
    delta_sun = 0.409 * np.sin(2 * np.pi * J / 365.0 - 1.39)
    omega_s = np.arccos(-np.tan(lat) * np.tan(delta_sun))

    Gsc = 0.0820
    Ra = (
        (24 * 60 / np.pi)
        * Gsc
        * dr
        * (
            omega_s * np.sin(lat) * np.sin(delta_sun)
            + np.cos(lat) * np.cos(delta_sun) * np.sin(omega_s)
        )
    )

    Rso = (0.75 + 2e-5 * z) * Ra

    albedo = 0.23
    Rns = (1 - albedo) * rs

    sigma = 4.903e-9
    tmax_K = tmax + 273.16
    tmin_K = tmin + 273.16

    Rnl = (
        sigma
        * ((tmax_K ** 4 + tmin_K ** 4) / 2.0)
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * (1.35 * np.minimum(rs / np.maximum(Rso, 1e-6), 1.0) - 0.35)
    )

    Rn = Rns - Rnl
    G = 0.0

    et0 = (
        0.408 * delta * (Rn - G)
        + gamma * (900.0 / (tmean + 273.0)) * u2 * (es - ea)
    ) / (delta + gamma * (1.0 + 0.34 * u2))

    et0 = np.where(et0 < 0, 0.0, et0)
    return et0


def compute_et0_daily(df, lat_col="lat_deg", elev_col="elevation_m"):
    """Add an 'ETo_mm' column to a daily climate DataFrame."""
    import numpy as np

    df = df.copy()
    lat_val = df[lat_col].iloc[0]
    elev_val = df[elev_col].iloc[0]

    lat_arr = np.full(len(df), lat_val)
    elev_arr = np.full(len(df), elev_val)
    doy = df["date"].dt.dayofyear.values

    df["ETo_mm"] = fao56_et0_daily(
        tmin_C=df["tmin_C"].values,
        tmax_C=df["tmax_C"].values,
        rh_mean_pct=df["rh_mean_pct"].values,
        rs_MJ_m2=df["rs_MJ_m2"].values,
        u2_m_s=df["u2_m_s"].values,
        elevation_m=elev_arr,
        lat_deg=lat_arr,
        doy=doy,
    )
    return df
