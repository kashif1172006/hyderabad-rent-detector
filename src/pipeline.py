import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class RentModelPipeline:

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.model = None
        self.residual_std = 0.0

    @staticmethod
    def _parse_bhk(bhk_str: str) -> int:
        if not isinstance(bhk_str, str):
            return np.nan
        digits = "".join(filter(str.isdigit, bhk_str))
        return int(digits) if digits else 1

    def load_and_clean(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_path)

        cols = [
            "type_bhk",
            "property_size",
            "bathroom",
            "locality",
            "furnishingDesc",
            "parking",
            "lift",
            "gym",
            "property_age",
            "rent_amount",
        ]
        df = df[cols].copy()

        df["bhk"] = df["type_bhk"].apply(self._parse_bhk)
        df["property_age"] = df["property_age"].apply(
            lambda x: max(0, x) if pd.notnull(x) else 0
        )
        df["lift"] = df["lift"].astype(int)
        df["gym"] = df["gym"].astype(int)

        df = df.dropna(
            subset=[
                "bhk",
                "property_size",
                "bathroom",
                "locality",
                "furnishingDesc",
                "rent_amount",
            ]
        )
        df = df[(df["property_size"] >= 150) & (df["rent_amount"] >= 3000)]

        # Trim extreme top/bottom 2% outliers
        lower, upper = df["rent_amount"].quantile([0.02, 0.98])
        df = df[(df["rent_amount"] >= lower) & (df["rent_amount"] <= upper)]

        df["locality"] = df["locality"].str.strip()
        df["parking"] = df["parking"].fillna("NONE")

        return df.drop(columns=["type_bhk"])

    def build_pipeline(self) -> Pipeline:
        num_cols = [
            "bhk",
            "property_size",
            "bathroom",
            "property_age",
            "lift",
            "gym",
        ]
        cat_cols = ["locality", "furnishingDesc", "parking"]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )

        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(n_estimators=100, random_state=42),
                ),
            ]
        )

    def train_and_evaluate(self, save_path: str = "model_bundle.pkl"):
        df = self.load_and_clean()
        X = df.drop("rent_amount", axis=1)
        y = df["rent_amount"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = self.build_pipeline()
        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        residuals = y_test - preds
        self.residual_std = float(np.std(residuals))

        print(f"Clean Hyderabad Listings Trained: {len(X_train)}")
        print(f"Test RMSE: ₹{rmse:,.2f} | R2 Score: {r2:.3f}")

        joblib.dump(
            {
                "model": self.model,
                "residual_std": self.residual_std,
                "localities": sorted(df["locality"].unique().tolist()),
            },
            save_path,
        )


if __name__ == "__main__":
    trainer = RentModelPipeline("data/raw_rent.csv")
    trainer.train_and_evaluate()
