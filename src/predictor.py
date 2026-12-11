import joblib
import pandas as pd


class RentPredictor:

    def __init__(self, bundle_path: str = "model_bundle.pkl"):
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.residual_std = bundle["residual_std"]
        self.localities = bundle["localities"]

    def analyze_listing(
        self, property_data: dict, listed_rent: float
    ) -> dict:
        input_df = pd.DataFrame([property_data])
        predicted_rent = float(self.model.predict(input_df)[0])

        # Calculate Z-score of the price difference
        diff = listed_rent - predicted_rent
        z_score = diff / self.residual_std if self.residual_std > 0 else 0

        if z_score > 1.0:
            verdict = "Overpriced"
        elif z_score < -1.0:
            verdict = "Undervalued (Great Deal)"
        else:
            verdict = "Fair Market Price"

        return {
            "predicted_rent": round(predicted_rent, 2),
            "listed_rent": listed_rent,
            "difference": round(diff, 2),
            "z_score": round(z_score, 2),
            "verdict": verdict,
        }
