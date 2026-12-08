# Team 9 — Week 4 deployment

Historical Capital Bikeshare hourly demand, 2011–2012.
Uses the same tuned Gradient Boosting pipeline as Week 3.

## Local (Python 3.11 or 3.12)

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

If model.joblib is absent, use `python evaluate.py` to recreate
the fitted model and ablation results. The serialized model
must only be loaded from this trusted project package.

## Public deployment

1. Create a GitHub repository containing these files at its
   root. Do not upload student IDs or personal documents.

2. Open https://share.streamlit.io/ and sign in; choose
   Create app, the repository, branch and `app.py`.

3. Choose Python 3.11 in Advanced settings; deploy.
   Set the app to public and copy its actual URL.

4. Open the URL in a private browser and on a different
   device/network without signing in. Submit the URL on
   the course platform and replace the pending URL in
   report and slides.

5. Demo: select 2012-08-26, hour 10, season 3, weather 1,
   temperature .74, humidity .66, wind .39, no holiday;
   click Predict. Explain the SHAP baseline and largest
   positive/negative bars. Try hour 3 or a working day at 8.
