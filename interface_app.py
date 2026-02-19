import joblib
import pandas as pd
import streamlit as st
import os

ARTIFACT_PATH = os.path.join("artifacts", "model.joblib")

st.set_page_config(page_title="Tanzania Math Performance Predictor", layout="wide")
st.title("Mathematics Performance Predictor – Tanzanian Secondary Schools")

if not os.path.exists(ARTIFACT_PATH):
    st.error(f"Model artifact not found at {ARTIFACT_PATH}. Please run train.py first.")
    st.stop()

pipeline = joblib.load(ARTIFACT_PATH)

st.markdown("""
This interface uses your trained machine learning model to predict the **mathematics grade**
(`NFTA.mathematics.grade`) based on key student, home, and school factors.

You do **not** need to fill every field – missing values will be handled automatically.
""")

col1, col2, col3 = st.columns(3)

with col1:
    geographical_zone = st.selectbox(
        "Geographical.zone",
        ["Coastal", "Lake", "Northern", "Southern Highlands", "Central", "Western", "Zanzibar", "Other"],
        index=None,
        placeholder="Select zone",
    )
    region = st.text_input("Region")
    district = st.text_input("District")
    location = st.selectbox(
        "Location",
        ["Urban", "Peri-urban", "Rural", ""],
        index=3,
    )
    school_type = st.selectbox(
        "Type.of.school",
        ["Government", "Private", "Faith-based", "Community", "Other", ""],
        index=0,
    )
    boarding_status = st.selectbox(
        "Boarding.status",
        ["Day", "Boarding", "Mixed", ""],
        index=0,
    )

with col2:
    gender = st.selectbox(
        "What.is.your.gender",
        ["Male", "Female", ""],
        index=1,
    )
    age = st.number_input("How.old.are.you.years", min_value=10, max_value=25, value=16)
    like_math = st.slider("How.much.do.you.like.mathematics.as.a.subject.0.10", 0, 10, 7)
    importance_math = st.slider("How.important.is.mathematics.for.achieving.your.academic.goals.0.10", 0, 10, 8)
    confidence_math = st.slider("How.confident.are.you.in.your.ability.to.solve.mathematics.problems.0.10", 0, 10, 7)
    future_use_math = st.slider(
        "To.what.extent.do.you.believe.mathematics.will.help.you.in.your.future.career.or.life.0.10",
        0,
        10,
        8,
    )

with col3:
    study_hours_math = st.slider(
        "On.average.how.many.hours.per.day.do.you.spend.studying.mathematics.after.regular.class.time",
        0.0,
        6.0,
        1.0,
        step=0.5,
    )
    homework_hours = st.slider("Hours.studying.homework.outside.class.hours", 0.0, 8.0, 2.0, step=0.5)
    meals_per_day = st.selectbox(
        "How.many.meals.do.you.usually.eat.per.day.during.school.days",
        [1, 2, 3, 4],
        index=2,
    )
    has_textbooks = st.selectbox(
        "Which.materials.do.you.have.at.home.to.support.your.studying.Select.all.that.apply.Mathematics.textbooks",
        ["Yes", "No", ""],
        index=0,
    )
    has_internet = st.selectbox(
        "Which.materials.do.you.have.at.home.to.support.your.studying.Select.all.that.apply.Internet.access.or.data.for.learning",
        ["Yes", "No", ""],
        index=1,
    )

if st.button("Predict Mathematics Grade", type="primary"):
    # Build a single-row DataFrame with the exact training column names
    instance = {
        "Geographical.zone": geographical_zone or None,
        "Region": region or None,
        "District": district or None,
        "Location": location or None,
        "Type.of.school": school_type or None,
        "Boarding.status": boarding_status or None,
        "What.is.your.gender": gender or None,
        "How.old.are.you.years": age,
        "How.much.do.you.like.mathematics.as.a.subject.0.10": like_math,
        "How.important.is.mathematics.for.achieving.your.academic.goals.0.10": importance_math,
        "How.confident.are.you.in.your.ability.to.solve.mathematics.problems.0.10": confidence_math,
        "To.what.extent.do.you.believe.mathematics.will.help.you.in.your.future.career.or.life.0.10": future_use_math,
        "On.average.how.many.hours.per.day.do.you.spend.studying.mathematics.after.regular.class.time": study_hours_math,
        "Hours.studying.homework.outside.class.hours": homework_hours,
        "How.many.meals.do.you.usually.eat.per.day.during.school.days": meals_per_day,
        "Which.materials.do.you.have.at.home.to.support.your.studying.Select.all.that.apply.Mathematics.textbooks": has_textbooks or None,
        "Which.materials.do.you.have.at.home.to.support.your.studying.Select.all.that.apply.Internet.access.or.data.for.learning": has_internet or None,
    }

    df = pd.DataFrame([instance])

    try:
        pred = pipeline.predict(df)[0]
        st.success(f"Predicted mathematics grade: **{pred}**")

        try:
            proba = pipeline.predict_proba(df)[0]
            # Build a small table of probabilities per class
            classes = getattr(pipeline.named_steps["model"], "classes_", None)
            if classes is not None:
                prob_df = pd.DataFrame({"Grade": classes, "Probability": proba})
                prob_df = prob_df.sort_values("Grade")
                st.subheader("Class probabilities")
                st.table(prob_df)
        except Exception:
            pass

    except Exception as e:
        st.error(f"Error while predicting: {e}")
