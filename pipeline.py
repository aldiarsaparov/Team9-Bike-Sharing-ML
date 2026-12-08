import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import Lasso
from sklearn.ensemble import GradientBoostingRegressor
BASE=['yr','mnth','hr','holiday','weekday','workingday','temp','hum','windspeed']
ENGINEERED=['hr_sin','hr_cos','temp_hum','rush_hour']
CAT=['season','weathersit']
INPUTS=BASE+CAT
ALPHA=0.10943342660062642
PARAMS=dict(learning_rate=0.11655589386532593,max_depth=6,min_samples_leaf=2,n_estimators=443,subsample=0.9329770563201687)
def add_features(X):
    X=X.copy(); X['weathersit']=X['weathersit'].replace(4,3)
    for c in ['hum','windspeed']: X[c]=X[c].replace(0,np.nan)
    X['hr_sin']=np.sin(2*np.pi*X['hr']/24); X['hr_cos']=np.cos(2*np.pi*X['hr']/24)
    X['temp_hum']=X['temp']*X['hum']; X['rush_hour']=(X['hr'].isin([7,8,17,18]) & (X['workingday']==1)).astype(int)
    return X
def make_pipeline(engineered=True,selection=True,tuned=True):
    return Pipeline([('features',FunctionTransformer(add_features)),('preprocessing',ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('standardize',StandardScaler())]),BASE+(ENGINEERED if engineered else [])),('cat',OneHotEncoder(handle_unknown='ignore'),CAT)])),('selector',SelectFromModel(Lasso(alpha=ALPHA)) if selection else 'passthrough'),('model',GradientBoostingRegressor(random_state=42,**(PARAMS if tuned else {})))])
def names(pipe):
    n=pipe.named_steps['preprocessing'].get_feature_names_out(); s=pipe.named_steps['selector']; return [v.split('__',1)[1] for v in (n if isinstance(s,str) else n[s.get_support()])]
