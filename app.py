from src.predictor import RentPredictor
import streamlit as st

st.set_page_config(page_title="Hyderabad Rent Detector", layout="centered")
st.title("🏙️ Hyderabad Rental Yield & Overpricing Detector")
st.write(
    "Estimate fair monthly rent and detect statistically overpriced listings."
)


# Load predictor once and cache it
@st.cache_resource
def load_predictor():
    return RentPredictor("model_bundle.pkl")


try:
    predictor = load_predictor()
except FileNotFoundError:
    st.error("Model bundle not found! Run `python src/pipeline.py` first.")
    st.stop()

# User Input Form
with st.form("rent_form"):
    col1, col2 = st.columns(2)

    with col1:
        locality = st.selectbox("Locality", predictor.localities)
        bhk = st.selectbox("BHK", [1, 2, 3, 4], index=1)
        property_size = st.number_input(
            "Property Size (sq.ft)", min_value=200, max_value=6000, value=1200
        )
        bathroom = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)

    with col2:
        furnishing = st.selectbox(
            "Furnishing Status", ["Semi", "Full", "Unfurnished"]
        )
        parking = st.selectbox(
            "Parking", ["BOTH", "TWO_WHEELER", "FOUR_WHEELER", "NONE"]
        )
        property_age = st.number_input(
            "Property Age (Years)", min_value=0, max_value=30, value=3
        )
        lift = st.checkbox("Lift Available", value=True)
        gym = st.checkbox("Gym Available", value=False)

    listed_rent = st.number_input(
        "Landlord's Listed Rent (₹ / month)",
        min_value=3000,
        max_value=200000,
        value=25000,
        step=500,
    )
    submitted = st.form_submit_button("Analyze Listing")

if submitted:
    property_features = {
        "bhk": bhk,
        "property_size": property_size,
        "bathroom": bathroom,
        "locality": locality,
        "furnishingDesc": furnishing,
        "parking": parking,
        "lift": int(lift),
        "gym": int(gym),
        "property_age": property_age,
    }

    result = predictor.analyze_listing(property_features, listed_rent)

    st.divider()
    st.subheader(f"Verdict: {result['verdict']}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Fair Rent", f"₹{result['predicted_rent']:,.0f}")
    m2.metric("Listed Rent", f"₹{result['listed_rent']:,.0f}")
    m3.metric(
        "Difference",
        f"₹{result['difference']:,.0f}",
        delta=f"{result['z_score']} std dev",
        delta_color="inverse",
    )
