import numpy as np,pandas as pd,sqlite3,json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier,IsolationForest,HistGradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error,f1_score,precision_score,recall_score,silhouette_score
from statsmodels.tsa.arima.model import ARIMA
P=Path(__file__).parent
r=np.random.default_rng(42)
n=10000
m=np.arange(n)%36; p=r.integers(0,5,n); s=r.integers(0,4,n)
q=np.maximum(1,np.round((70+15*p)*(1+.15*np.sin(2*np.pi*m/12))*(1+.012*m)*r.lognormal(0,.22,n))).astype(int)
lead=r.normal(25+4*s,4,n).clip(5); risk=(lead>36).astype(int); anomaly=np.zeros(n,int); idx=r.choice(n,100,False); anomaly[idx]=1;q[idx]*=4
raw=pd.DataFrame(dict(month=m,product=p,supplier=s,wafers=q,lead_days=lead,risk=risk,anomaly=anomaly));raw.to_csv(P/'orders.csv',index=False)
assert len(raw)==10000 and raw.wafers.min()>0 and raw.anomaly.sum()==100
with sqlite3.connect(P/'demand.db') as c:
 raw.to_sql('orders',c,if_exists='replace',index=False)
 monthly=pd.read_sql_query('select month,product,sum(wafers) as demand from orders group by month,product order by month,product',c)
monthly.to_csv(P/'monthly.csv',index=False)
# aggregate forecasting, fixed three-month holdout
series=monthly.groupby('month').demand.sum(); train=series.iloc[:33]; actual=series.iloc[33:]; preds={'seasonal_naive':series.iloc[21:24].to_numpy(),'ARIMA':ARIMA(train,order=(1,1,1)).fit().forecast(3).to_numpy()}
# pooled product-level lag model, recursive forecast
wide=monthly.pivot(index='month',columns='product',values='demand'); rows=[]
for t in range(12,33):
 for k in range(5): rows.append([t,k,wide.loc[t-1,k],wide.loc[t-12,k],wide.loc[t,k]])
a=np.array(rows); model=HistGradientBoostingRegressor(max_iter=100,random_state=42).fit(a[:,:4],a[:,4]); w=wide.loc[:32].copy(); out=[]
for t in range(33,36):
 v=model.predict([[t,k,w.loc[t-1,k],w.loc[t-12,k]] for k in range(5)]);w.loc[t]=v;out.append(sum(v))
preds['gradient_boosting']=out
forecast=pd.DataFrame({'month':actual.index,'actual':actual.values,**preds});forecast.to_csv(P/'forecast.csv',index=False)
metrics={'forecast':{k:{'MAE':float(mean_absolute_error(actual,v)),'RMSE':float(mean_squared_error(actual,v)**.5),'MAPE_pct':float(np.mean(abs((actual-v)/actual))*100)} for k,v in preds.items()}}
# risk label based on future lead time, predict from available supplier/product/month and order volume, not lead itself
X=raw[['month','product','supplier','wafers']]; tr=m<27; te=~tr
clf=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=2,class_weight='balanced').fit(X[tr],risk[tr]); y=clf.predict(X[te]); metrics['classification']={'F1':f1_score(risk[te],y),'precision':precision_score(risk[te],y,zero_division=0),'recall':recall_score(risk[te],y)}
features=raw[['wafers','lead_days']]; scaler=StandardScaler().fit(features[tr]); z=scaler.transform(features); km=KMeans(n_clusters=3,n_init=10,random_state=42).fit(z[tr]); labels=km.predict(z); metrics['clustering']={'silhouette':silhouette_score(z[te],labels[te]),'counts':np.bincount(labels).tolist()}
iso=IsolationForest(contamination=.01,random_state=42,n_estimators=100).fit(z[tr]); flags=iso.predict(z)==-1; metrics['anomaly']={'precision':precision_score(anomaly[te],flags[te],zero_division=0),'recall':recall_score(anomaly[te],flags[te]),'F1':f1_score(anomaly[te],flags[te]),'test_injected':int(anomaly[te].sum()),'test_detected':int((flags[te]& (anomaly[te]==1)).sum())}
raw.assign(cluster=labels,flag=flags).to_csv(P/'segments.csv',index=False)
(P/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2))
