"""Deterministic dataset generator for House Price Prediction using XGBoost."""

from pathlib import Path
import numpy as np
import pandas as pd


NEIGHBORHOOD_PREMIUM = {
    "OldTown": 0.78,
    "Suburbia": 0.94,
    "Midtown": 1.08,
    "Northgate": 1.02,
    "Oakridge": 1.15,
    "TechPark": 1.24,
    "Lakeside": 1.32,
    "Waterfront": 1.52,
}


def generate_house_prices_dataset(n_samples: int = 2800, seed: int = 42, reference_year: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    neighborhoods = list(NEIGHBORHOOD_PREMIUM.keys())
    neighborhood = rng.choice(neighborhoods, size=n_samples, p=[0.12, 0.18, 0.14, 0.14, 0.14, 0.12, 0.10, 0.06])
    overall_qual = rng.integers(3, 11, size=n_samples)
    gr_liv_area_sqft = (900 + overall_qual * 220 + rng.normal(0, 320, size=n_samples)).clip(650, 4600).round().astype(int)
    lot_area_sqft = (rng.lognormal(mean=9.05, sigma=0.38, size=n_samples)).clip(2200, 42000).round().astype(int)
    total_bsmt_sqft = np.where(
        rng.uniform(0, 1, n_samples) < 0.08,
        0,
        (gr_liv_area_sqft * rng.uniform(0.45, 0.85, n_samples)).round().astype(int),
    )
    year_built = rng.integers(1955, 2025, size=n_samples)
    remod_delta = np.where(rng.uniform(0, 1, n_samples) < 0.45, rng.integers(2, 28, n_samples), 0)
    year_remod = np.minimum(reference_year, year_built + remod_delta)
    bedrooms = np.clip((gr_liv_area_sqft / 580 + rng.integers(-1, 2, size=n_samples)).round().astype(int), 1, 6)
    full_bathrooms = np.clip((gr_liv_area_sqft / 850 + rng.uniform(-0.3, 0.7, size=n_samples)).round().astype(int), 1, 4)
    garage_cars = np.clip((overall_qual / 3.2 + rng.normal(0, 0.6, size=n_samples)).round().astype(int), 0, 4)
    central_air = np.where(year_built >= 1985, rng.choice([1, 0], size=n_samples, p=[0.94, 0.06]), rng.choice([1, 0], size=n_samples, p=[0.72, 0.28]))
    fireplaces = np.clip((overall_qual / 5.0 + rng.normal(0, 0.55, size=n_samples)).round().astype(int), 0, 3)
    distance_to_cbd_km = np.round(rng.uniform(1.5, 28.0, size=n_samples), 2)
    school_rating = np.clip(np.round(4.0 + (overall_qual - 5) * 0.45 + rng.normal(0, 1.1, size=n_samples), 1), 2.0, 10.0)

    loc_mult = np.array([NEIGHBORHOOD_PREMIUM[n] for n in neighborhood])
    age = reference_year - year_built
    remod_age = reference_year - year_remod

    base_value = (
        65_000
        + gr_liv_area_sqft * (92.0 + 11.5 * overall_qual)
        + total_bsmt_sqft * 38.0
        + np.sqrt(lot_area_sqft) * 260.0
        + (overall_qual ** 2.15) * 2_250.0
        + garage_cars * 14_500.0
        + full_bathrooms * 11_000.0
        + fireplaces * 6_500.0
        + central_air * 13_000.0
        + school_rating * 5_800.0
        - age * 920.0
        - remod_age * 450.0
        - distance_to_cbd_km * 1_850.0
    )
    sale_price = (base_value * loc_mult * rng.normal(1.0, 0.045, size=n_samples)).clip(65_000, 1_800_000).round(-2)

    return pd.DataFrame(
        {
            "neighborhood": neighborhood,
            "overall_qual": overall_qual,
            "gr_liv_area_sqft": gr_liv_area_sqft,
            "lot_area_sqft": lot_area_sqft,
            "total_bsmt_sqft": total_bsmt_sqft,
            "year_built": year_built,
            "year_remod": year_remod,
            "bedrooms": bedrooms,
            "full_bathrooms": full_bathrooms,
            "garage_cars": garage_cars,
            "central_air": central_air,
            "fireplaces": fireplaces,
            "distance_to_cbd_km": distance_to_cbd_km,
            "school_rating": school_rating,
            "sale_price": sale_price.astype(int),
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "house_prices.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_house_prices_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
