from pathlib import Path
from datetime import date
import joblib, pandas as pd, numpy as np, streamlit as st, shap, matplotlib.pyplot as plt
from pipeline import INPUTS, names
P=Path(__file__).resolve().parent
st.set_page_config(page_title='Team 9 | Bike demand',layout='wide')
@st.cache_resource
def load():
    p=joblib.load(P/'model.joblib'); return p,shap.TreeExplainer(p[-1],feature_perturbation='tree_path_dependent')
p,explainer=load()
st.title('Hourly bike rental demand'); st.caption('Team 9 | Capital Bikeshare | 2011–2012 historical scenario explorer')
st.info('This model estimates system-wide hourly rentals under historical conditions. It is not a live 2026 forecast. Weather inputs are normalized to the dataset scale.')
with st.form('scenario'):
    a,b=st.columns(2)
    with a:
        d=st.date_input('Date',date(2012,8,26),min_value=date(2011,1,1),max_value=date(2012,12,31)); hr=st.slider('Hour',0,23,10); holiday=st.checkbox('Public holiday'); season=st.selectbox('Season code',[1,2,3,4],index=2,format_func=lambda s:f'{s} — '+['winter / early year','spring','summer','fall'][s-1])
    with b:
        weather=st.selectbox('Weather category',[1,2,3,4],format_func=lambda w:{1:'1 Clear / partly cloudy',2:'2 Mist / cloudy',3:'3 Light rain or snow',4:'4 Severe (merged into 3)'}[w]); temp=st.slider('Normalized temperature (0–1)',0.,1.,.74,.01); hum=st.slider('Relative humidity (0–1)',0.,1.,.66,.01); wind=st.slider('Normalized wind speed (0–1)',0.,1.,.39,.01)
    submitted=st.form_submit_button('Predict rentals',type='primary')
if submitted:
    row=dict(yr=d.year-2011,mnth=d.month,hr=hr,holiday=int(holiday),weekday=(d.weekday()+1)%7,workingday=int(d.weekday()<5 and not holiday),temp=temp,hum=hum,windspeed=wind,season=season,weathersit=weather)
    x=pd.DataFrame([row],columns=INPUTS); pred=float(p.predict(x)[0]); z=p[:-1].transform(x); exp=explainer(z); exp.feature_names=names(p); base=float(np.asarray(exp.base_values).reshape(-1)[0]); vals=exp.values[0]
    st.metric('Predicted hourly rentals',f'{max(0,pred):.0f}'); st.caption(f'Raw model output: {pred:.2f}. Display count is rounded and floored at zero. SHAP explains the raw output.')
    fig=plt.figure(figsize=(8,5)); shap.plots.waterfall(exp[0],max_display=12,show=False); st.pyplot(plt.gcf(),clear_figure=True); plt.close('all')
    order=np.argsort(np.abs(vals))[::-1]; st.dataframe(pd.DataFrame({'Feature':np.array(names(p))[order],'Contribution (rentals)':vals[order]}),hide_index=True); st.write(f'Baseline {base:.1f} + feature contributions {vals.sum():+.1f} = {pred:.1f} rentals. Positive contributions raise the prediction; negative ones lower it. These are model explanations, not causal effects.')
