import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

MODEL_PATH = "model.pkl"
DATA_PATH = "adult.csv"

FEATURE_COLUMNS = [
    "age",
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "gender",
    "hours_per_week",
    "capital_gain",
    "capital_loss",
    "native_country",
]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "gender",
    "native_country",
]

NUMERIC_FEATURES = [
    "age",
    "hours_per_week",
    "capital_gain",
    "capital_loss",
]


def build_model():
    df = pd.read_csv(DATA_PATH)

    # convert CSV column names with hyphen to underscore
    df.columns = [c.strip().replace("-", "_") for c in df.columns]

    # convert target column
    df["income"] = df["income"].map({"<=50K": 0, ">50K": 1})

    X = df[FEATURE_COLUMNS]
    y = df["income"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                NUMERIC_FEATURES
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]),
                CATEGORICAL_FEATURES
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )

    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return model


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    model = build_model()
    return model


st.set_page_config(
    page_title="Salary Predictor",
    page_icon="💼",
    layout="centered"
)

st.title("💼 Income Prediction App")
st.write("Enter employee details to predict salary category.")

model = load_model()

with st.form("prediction_form"):
    age = st.number_input("Age", min_value=17, max_value=90, value=35)

    workclass = st.selectbox(
        "Workclass",
        ["Private", "Self-emp-not-inc", "State-gov"]
    )

    education = st.selectbox(
        "Education",
        ["Bachelors", "HS-grad", "Some-college", "Masters", "Assoc-voc", "Assoc-acdm"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Never-married", "Married-civ-spouse", "Divorced", "Married-spouse-absent"]
    )

    occupation = st.selectbox(
        "Occupation",
        ["Adm-clerical", "Exec-managerial", "Handlers-cleaners",
         "Prof-specialty", "Other-service", "Sales"]
    )

    relationship = st.selectbox(
        "Relationship",
        ["Not-in-family", "Husband", "Wife", "Own-child", "Unmarried"]
    )

    race = st.selectbox(
        "Race",
        ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo"]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    hours_per_week = st.number_input(
        "Hours Per Week",
        min_value=1,
        max_value=100,
        value=40
    )

    capital_gain = st.number_input(
        "Capital Gain",
        min_value=0,
        value=0
    )

    capital_loss = st.number_input(
        "Capital Loss",
        min_value=0,
        value=0
    )

    native_country = st.selectbox(
        "Native Country",
        ["United-States", "India", "Mexico", "Cuba", "Jamaica"]
    )

    submitted = st.form_submit_button("Predict")


if submitted:
    input_df = pd.DataFrame([{
        "age": age,
        "workclass": workclass,
        "education": education,
        "marital_status": marital_status,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "gender": gender,
        "hours_per_week": hours_per_week,
        "capital_gain": capital_gain,
        "capital_loss": capital_loss,
        "native_country": native_country,
    }])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success("Prediction: Income > $50K")
    else:
        st.info("Prediction: Income <= $50K")

    st.metric("Confidence", f"{probability * 100:.1f}%")