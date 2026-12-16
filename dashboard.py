import streamlit as st
import pandas as pd,json
from pathlib import Path
P=Path(__file__).parent
st.set_page_config(page_title='Wafer Demand Analytics',layout='wide')
st.title('Semiconductor Demand Analytics');st.caption('Synthetic data demonstration — not company data')
f=pd.read_csv(P/'forecast.csv'); d=pd.read_csv(P/'segments.csv'); m=json.loads((P/'metrics.json').read_text())
st.header('Aggregate forecast — held-out months');st.line_chart(f.set_index('month'));st.dataframe(pd.DataFrame(m['forecast']).T)
st.header('Demand exploration'); products=st.multiselect('Product',sorted(d['product'].unique()),default=sorted(d['product'].unique())); suppliers=st.multiselect('Supplier',sorted(d.supplier.unique()),default=sorted(d.supplier.unique())); d=d[d['product'].isin(products)&d.supplier.isin(suppliers)];st.metric('Orders',len(d));st.metric('Flagged orders',int(d.flag.sum()));st.bar_chart(d.groupby('cluster').size());st.line_chart(d.groupby('month').wafers.sum());st.dataframe(d[d.flag]);st.json({k:v for k,v in m.items() if k!='forecast'})
