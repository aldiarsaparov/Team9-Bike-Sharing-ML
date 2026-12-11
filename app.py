
from pathlib import Path
from datetime import date

import joblib
import pandas as pd
import numpy as np
import streamlit as st
import shap
import matplotlib.pyplot as plt

from pipeline import INPUTS, names

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Team 9 | Bike Demand",
    layout="wide"
)


@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "model.joblib")

    explainer = shap.TreeExplainer(
        model[-1],
        feature_perturbation="tree_path_dependent"
    )

    return model, explainer


@st.cache_data
def load_dataset():
    return pd.read_csv(BASE_DIR / "hour.csv")


model, explainer = load_model()
dataset = load_dataset()


st.title("Hourly Bike Rental Demand Prediction")

st.caption(
    "Team 9 | MSc Machine Learning | Capital Bikeshare"
)

st.write(
    "This application predicts the number of bike rentals "
    "per hour based on time, calendar and weather conditions."
)

st.info(
    "The model was trained on historical data from 2011–2012. "
    "Weather inputs are normalized between 0 and 1. "
    "This application is not a real-time forecast."
)



st.header("1. Enter prediction parameters")

with st.form("scenario"):

    calendar_column, weather_column = st.columns(2)

    with calendar_column:

        st.subheader("Date and time")

        selected_date = st.date_input(
            "Date",
            value=date(2012, 8, 26),
            min_value=date(2011, 1, 1),
            max_value=date(2012, 12, 31)
        )

        hour = st.slider(
            "Hour of the day",
            min_value=0,
            max_value=23,
            value=10
        )

        holiday = st.checkbox("Public holiday")

        season_names = {
            1: "Winter / early year",
            2: "Spring",
            3: "Summer",
            4: "Fall"
        }

        season = st.selectbox(
            "Season",
            options=[1, 2, 3, 4],
            index=2,
            format_func=lambda value: season_names[value]
        )

    with weather_column:

        st.subheader("Weather conditions")

        weather_names = {
            1: "Clear or partly cloudy",
            2: "Mist or cloudy",
            3: "Light rain or snow",
            4: "Severe weather (merged into category 3)"
        }

        weather = st.selectbox(
            "Weather category",
            options=[1, 2, 3, 4],
            format_func=lambda value: weather_names[value]
        )

        temperature = st.slider(
            "Normalized temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.74,
            step=0.01
        )

        humidity = st.slider(
            "Relative humidity",
            min_value=0.0,
            max_value=1.0,
            value=0.66,
            step=0.01
        )

        wind_speed = st.slider(
            "Normalized wind speed",
            min_value=0.0,
            max_value=1.0,
            value=0.39,
            step=0.01
        )

    submitted = st.form_submit_button(
        "Predict rentals",
        type="primary"
    )


if submitted:

    input_data = {
        "yr": selected_date.year - 2011,
        "mnth": selected_date.month,
        "hr": hour,
        "holiday": int(holiday),
        "weekday": (selected_date.weekday() + 1) % 7,
        "workingday": int(
            selected_date.weekday() < 5 and not holiday
        ),
        "temp": temperature,
        "hum": humidity,
        "windspeed": wind_speed,
        "season": season,
        "weathersit": weather
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=INPUTS
    )

    prediction = float(model.predict(input_df)[0])

    predicted_count = round(max(0, prediction))


    actual_row = dataset[
        (dataset["dteday"] == selected_date.isoformat()) &
        (dataset["hr"] == hour)
    ]

    actual_value = None

    if not actual_row.empty:
        actual_value = int(actual_row.iloc[0]["cnt"])


    st.divider()
    st.header("2. Prediction results")

    prediction_col, actual_col, error_col, percentage_col = (
        st.columns(4)
    )

    with prediction_col:

        st.metric(
            label="Predicted rentals",
            value=predicted_count
        )

    with actual_col:

        if actual_value is not None:
            st.metric(
                label="Actual rentals",
                value=actual_value
            )
        else:
            st.metric(
                label="Actual rentals",
                value="N/A"
            )

    with error_col:

        if actual_value is not None:

            absolute_error = abs(
                actual_value - predicted_count
            )

            st.metric(
                label="Absolute difference",
                value=absolute_error
            )

        else:
            st.metric(
                label="Absolute difference",
                value="N/A"
            )

    with percentage_col:

        if actual_value is not None and actual_value > 0:

            percentage_error = (
                abs(actual_value - predicted_count)
                / actual_value
            ) * 100

            st.metric(
                label="Percentage difference",
                value=f"{percentage_error:.2f}%"
            )

        else:
            st.metric(
                label="Percentage difference",
                value="N/A"
            )


    # Compare predicted and actual rental counts

    if actual_value is not None:

        comparison_df = pd.DataFrame({
            "Type": ["Predicted", "Actual"],
            "Rentals": [predicted_count, actual_value]
        })

        st.bar_chart(
            comparison_df,
            x="Type",
            y="Rentals"
        )

        difference = predicted_count - actual_value

        if difference > 0:

            st.write(
                f"The prediction is {difference} rentals "
                "higher than the historical value."
            )

        elif difference < 0:

            st.write(
                f"The prediction is {abs(difference)} rentals "
                "lower than the historical value."
            )

        else:

            st.write(
                "The prediction matches the historical value."
            )

        st.caption(
            "The actual rental count is retrieved from hour.csv "
            "for the selected date and hour. If the selected "
            "weather or calendar conditions differ from the "
            "historical observation, this comparison represents "
            "a hypothetical scenario rather than a direct "
            "prediction error."
        )

    else:

        st.warning(
            "No historical observation was found for the "
            "selected date and hour. The model prediction "
            "is still available."
        )

    st.caption(
        f"Raw model prediction: {prediction:.2f}. "
        "The displayed rental count is rounded and "
        "cannot be negative."
    )


    transformed_data = model[:-1].transform(input_df)

    explanation = explainer(transformed_data)

    feature_names = names(model)

    explanation.feature_names = feature_names

    base_value = float(
        np.asarray(explanation.base_values).reshape(-1)[0]
    )

    shap_values = explanation.values[0]


    st.divider()

    st.header("3. Why did the model make this prediction?")

    st.write(
        "The SHAP waterfall plot shows how individual "
        "features increase or decrease the predicted "
        "number of bike rentals."
    )

    plt.figure(figsize=(8, 5))

    shap.plots.waterfall(
        explanation[0],
        max_display=12,
        show=False
    )

    st.pyplot(
        plt.gcf(),
        clear_figure=True
    )

    plt.close("all")


    sorted_indices = np.argsort(
        np.abs(shap_values)
    )[::-1]

    contribution_df = pd.DataFrame({
        "Feature": np.array(feature_names)[sorted_indices],
        "Contribution (rentals)": shap_values[sorted_indices]
    })

    st.header("4. Feature contributions")

    st.dataframe(
        contribution_df,
        hide_index=True
    )


    total_contribution = shap_values.sum()

    st.subheader("Prediction breakdown")

    st.write(
        f"Baseline prediction: {base_value:.1f} rentals"
    )

    st.write(
        f"Total feature contribution: "
        f"{total_contribution:+.1f} rentals"
    )

    st.write(
        f"Final prediction: {prediction:.1f} rentals"
    )

    st.info(
        "Positive SHAP values increase the prediction, "
        "while negative values decrease it. "
        "SHAP explains model behavior, not causal effects."
    )
