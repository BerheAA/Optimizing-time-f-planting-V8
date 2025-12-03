
import numpy as np

def simulate_yield_for_location_crop(planting_doy, years, crop_row):
    """Toy yield simulator; replace with DSSAT/APSIM/ML in production."""
    best_doy = crop_row.get("optimum_planting_doy", 120)
    peak = crop_row.get("peak_yield_tha", 8.0)
    median_y = peak - 0.002 * (planting_doy - best_doy) ** 2
    n_years = len(years)
    noise = np.random.normal(0, 0.3, size=n_years)
    y = median_y + noise
    y = np.maximum(y, 0.0)
    return y
