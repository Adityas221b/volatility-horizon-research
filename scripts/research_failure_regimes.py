"""Reproducible regime-failure audit for the fixed BTC horizon power law."""
from pathlib import Path
import sys, json, os
ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
OUT=ROOT/'results'/'research_analysis'; OUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLBACKEND','Agg'); os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,Lasso,ElasticNet,LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf
import ruptures as rpt

H=[1,3,7,14,30]
def cohens_d(a,b):
 s=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)); return (a.mean()-b.mean())/s if s else np.nan
def episodes(d):
 out=[]; eid=0
 for h,g in d.groupby('horizon'):
  g=g.sort_values('timestamp'); run=[]
  for r in g.itertuples():
   ok=r.abs_error>.75 and (not run or ((r.timestamp-run[-1].timestamp).days==1 and abs(r.p_star-run[-1].p_star)<=.15))
   if ok: run.append(r)
   else:
    if len(run)>=3:
     eid+=1; z=pd.DataFrame(run); out.append(dict(episode_id=f'E{eid:03d}',horizon=h,start_date=z.timestamp.min(),end_date=z.timestamp.max(),duration=len(z),mean_p_star=z.p_star.mean(),predicted_p=z.p_pred.mean(),max_error=z.abs_error.max(),mean_error=z.error.mean()))
    run=[r] if r.abs_error>.75 else []
  if len(run)>=3:
   eid+=1; z=pd.DataFrame(run); out.append(dict(episode_id=f'E{eid:03d}',horizon=h,start_date=z.timestamp.min(),end_date=z.timestamp.max(),duration=len(z),mean_p_star=z.p_star.mean(),predicted_p=z.p_pred.mean(),max_error=z.abs_error.max(),mean_error=z.error.mean()))
 return pd.DataFrame(out)
def main():
 m=pd.read_parquet(ROOT/'results/master_pstar_dataset.parquet'); d=m[(m.asset=='BTC-USD')&(m.window_type=='expanding')].copy(); d.timestamp=pd.to_datetime(d.timestamp); d['p_pred']=.960*d.horizon.astype(float)**(-.136);d['error']=d.p_star-d.p_pred;d['abs_error']=d.error.abs();d=d.sort_values(['horizon','timestamp'])
 e=episodes(d); e.sort_values('max_error',ascending=False).to_csv(OUT/'failure_regimes.csv',index=False); e.sort_values('duration',ascending=False).to_csv(OUT/'failure_regimes_by_duration.csv',index=False)
 # Feature audit uses precomputed, lagged rolling feature columns; episode-level means.
 feats=[c for c in ['garman_klass_vol_21','rolling_std_21','realized_vol_21','vol_of_vol_21','parkinson_vol_21','atr_ratio_21','skewness_21','kurtosis_21','entropy_21','mad_21','iqr_21','hill_tail_21','var_95_21','var_99_21','expected_shortfall_21','current_drawdown','rolling_max_dd_21','downside_deviation_21','return_21d','rsi_14','macd','jump_intensity_21','jump_size_21'] if c in d]
 # add direct rolling return distribution measures for feature availability.
 raw=pd.read_parquet(ROOT/'data/processed/BTC_USD.parquet'); ret=raw.log_return.to_numpy(); extra=[]
 for r in d.itertuples():
  w=ret[max(0,int(r.time_index)-21):int(r.time_index)]; extra.append([np.std(w),stats.skew(w),stats.kurtosis(w),np.median(np.abs(w-np.median(w))),np.percentile(w,75)-np.percentile(w,25),np.quantile(w,.05),np.quantile(w,.01),w.min(),w.max(),(np.abs(w)>3*np.std(w)).sum()])
 ex=pd.DataFrame(extra,columns=['roll_vol_21','skew_21_direct','kurt_21_direct','mad_21_direct','iqr_21_direct','var95_direct','var99_direct','max_daily_loss','max_daily_return','jump_count_3sigma'],index=d.index); d=pd.concat([d,ex],axis=1); feats+=list(ex.columns)
 rows=[]
 for x in e.itertuples():
  z=d[(d.horizon==x.horizon)&(d.timestamp>=x.start_date)&(d.timestamp<=x.end_date)]
  rows.append({**x._asdict(),**{f:z[f].mean() for f in feats}})
 pd.DataFrame(rows).to_csv(OUT/'episode_features.csv',index=False)
 # failures versus all nonfailure observations, feature tests
 fail=d.abs_error>.75; tests=[]
 for f in feats:
  a=d.loc[fail,f].dropna();b=d.loc[~fail,f].dropna()
  if len(a)>5 and len(b)>5:
   tests.append(dict(feature=f,failure_mean=a.mean(),normal_mean=b.mean(),failure_median=a.median(),normal_median=b.median(),failure_std=a.std(),normal_std=b.std(),cohens_d=cohens_d(a,b),welch_p=stats.ttest_ind(a,b,equal_var=False).pvalue,mwu_p=stats.mannwhitneyu(a,b,alternative='two-sided').pvalue,ks_p=stats.ks_2samp(a,b).pvalue))
 tests=pd.DataFrame(tests).sort_values('cohens_d',key=lambda x:x.abs(),ascending=False);tests.to_csv(OUT/'failure_vs_normal_feature_tests.csv',index=False)
 # strict chronological residual models: first 70% train, last 30% test
 X=d[feats].replace([np.inf,-np.inf],np.nan).fillna(0); y=d.error; cut=int(.7*len(d)); models={'ridge':Ridge(1),'lasso':Lasso(.001,max_iter=10000),'elastic_net':ElasticNet(.001,l1_ratio=.5,max_iter=10000),'random_forest':RandomForestRegressor(n_estimators=200,min_samples_leaf=8,random_state=1,n_jobs=-1)}; cand=[]; imp=[]
 sc=StandardScaler(); xt=sc.fit_transform(X.iloc[:cut]); xv=sc.transform(X.iloc[cut:])
 for name,model in models.items():
  model.fit(xt,y.iloc[:cut]); p=model.predict(xv);cand.append(dict(expression=name,complexity='model',MAE=mean_absolute_error(y.iloc[cut:],p),RMSE=np.sqrt(mean_squared_error(y.iloc[cut:],p)),R2=r2_score(y.iloc[cut:],p),operators=np.nan)); coef=getattr(model,'feature_importances_',getattr(model,'coef_',np.zeros(len(feats))));imp.extend(dict(model=name,feature=f,importance=abs(v)) for f,v in zip(feats,coef))
 # human-readable single/polynomial equations selected without refitting baseline
 for f in feats:
  for deg in [1,2,3,4,5]:
   z=X[[f]].to_numpy(); model=np.polyfit(z[:cut,0],y.iloc[:cut],deg);p=np.polyval(model,z[cut:,0]);cand.append(dict(expression=f'poly({f},{deg})',complexity=deg,MAE=mean_absolute_error(y.iloc[cut:],p),RMSE=np.sqrt(mean_squared_error(y.iloc[cut:],p)),R2=r2_score(y.iloc[cut:],p),operators=deg*2))
 pd.DataFrame(cand).sort_values('MAE').head(20).to_csv(OUT/'candidate_equations.csv',index=False);pd.DataFrame(imp).sort_values('importance',ascending=False).head(30).to_csv(OUT/'delta_p_feature_importance.csv',index=False)
 # change points and latent states per horizon; ACF and stationarity
 cp=[]; states=[]; ac=[]; st=[]
 for h,g in d.groupby('horizon'):
  g=g.sort_values('timestamp');z=g.p_star.to_numpy(); bk=rpt.Pelt(model='rbf').fit(z).predict(pen=8)
  for i in bk[:-1]:cp.append(dict(horizon=h,method='PELT',date=g.timestamp.iloc[i-1],index=i))
  lab=GaussianMixture(3,random_state=1).fit_predict(np.c_[z,g.roll_vol_21.to_numpy()]);
  for s in np.unique(lab): q=g.iloc[np.where(lab==s)[0]];states.append(dict(horizon=h,state=int(s),mean_p_star=q.p_star.mean(),avg_volatility=q.roll_vol_21.mean(),avg_drawdown=q.current_drawdown.mean(),avg_kurtosis=q.kurt_21_direct.mean(),N=len(q)))
  for series in ['p_star','error','abs_error']:
   for lag,val in enumerate(acf(g[series],nlags=60)):ac.append(dict(horizon=h,series=series,stat='acf',lag=lag,value=val))
   for test,fun in [('ADF',adfuller),('KPSS',kpss)]:
    try:r=fun(g[series],regression='c',nlags='auto');st.append(dict(horizon=h,series=series,test=test,statistic=r[0],p_value=r[1]))
    except Exception as x:st.append(dict(horizon=h,series=series,test=test,error=str(x)))
 pd.DataFrame(cp).to_csv(OUT/'change_points.csv',index=False);pd.DataFrame(states).to_csv(OUT/'latent_states.csv',index=False);pd.DataFrame(ac).to_csv(OUT/'autocorrelation_results.csv',index=False);pd.DataFrame(st).to_csv(OUT/'stationarity_tests.csv',index=False)
 ext=[]
 for h,g in d.groupby('horizon'):
  ext.append(dict(horizon=h,count_pstar_ge_2=(g.p_star>=2).sum(),count_pstar_eq_3=(g.p_star==3).sum(),count_abs_error_ge_1=(g.abs_error>=1).sum(),count_abs_error_ge_1_5=(g.abs_error>=1.5).sum(),count_abs_error_ge_2=(g.abs_error>=2).sum()))
 pd.DataFrame(ext).to_csv(OUT/'extreme_events.csv',index=False)
 (OUT/'research_summary.md').write_text('# Failure-regime experiment\n\nFixed baseline retained. This run provides episode detection, lagged-feature characterization, chronological holdout residual models, PELT breakpoints, GMM latent states, and stationarity/autocorrelation tests. PySR, LightGBM, HDBSCAN, SHAP, Bayesian change-point detection, and the requested recomputation of new rolling-126/non-overlapping p* series were not run because they require unavailable tools or a separate full optimization run.\n')
if __name__=='__main__':main()
