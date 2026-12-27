"""Clusters from the original (unfiltered) universe; 12-month freshness applied only when choosing long/short names.
argv: variant seed outjson
 F1  = original 25%-screened records; cluster R&D mean (long/short gate) computed over FRESH pool members only
 F2  = original records; gate mean over the whole pool incl. stale values (original gate), candidates restricted to fresh
 F1b = no 25% screen (B1 records) + F1 rule
"""
import sys, importlib.util, unicodedata, json
from pathlib import Path
import numpy as np, pandas as pd
var='F1_rule'; s0,s1,out=int(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3])
PKG=Path(os.environ.get('QUANTIFI_ROOT', '../data/team_project'))/'rdme_pkg'; D=PKG/'data'
path=next(f for f in PKG.glob('rd_me_MST_*.py') if '중위값' in unicodedata.normalize('NFC',f.name))
spec=importlib.util.spec_from_file_location('adapter',path);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
s=a.s

def load_rnd_custom(me_index):
    rn=pd.read_parquet(D/'rnd_merged.parquet')
    fs=pd.read_csv(D/'매출액.csv',dtype=str,low_memory=False);fs['code6']=fs['코드'].str[1:]
    sales=fs.set_index('code6').iloc[:,6:-1];sales=sales.loc[~sales.index.duplicated()].T
    sales.index=pd.to_datetime(sales.index,errors='coerce');sales=sales[sales.index.notna()]
    sales=sales.apply(lambda c:pd.to_numeric(c.astype(str).str.replace(',',''),errors='coerce'))*1000
    sy=sales.resample('YE').last();sy.index=sy.index.year
    rn['sales']=[sy.at[f,t] if f in sy.index and t in sy else np.nan for t,f in zip(rn.ticker,rn.fy)]
    if var not in ('F1b','F1b_15'):   # original screen, identical to the original loader
        dev=(rn.rnd_won/rn.sales*100/rn.ratio-1).abs(); rn=rn[(dev<=.25)|dev.isna()]
    rn=rn[rn.rnd_won.notna()&rn.rcept_dt.notna()].drop_duplicates(['ticker','fy']).copy()
    codes=pd.read_csv(D/'universe_codes.csv',dtype=str); mp=dict(zip(codes.code6,codes.name))
    rn['nm']=rn.ticker.map(mp).fillna(rn.name.str.replace(r'^\(주\)|\(주\)$','',regex=True))
    rn['rcept_dt']=pd.to_datetime(rn.rcept_dt); rn['avail']=rn.rcept_dt+pd.offsets.MonthEnd(1)
    rn=rn.sort_values(['nm','avail','fy'])
    val=rn.pivot_table(index='avail',columns='nm',values='rnd_won',aggfunc='last').resample('ME').last()
    pub=rn.pivot_table(index='avail',columns='nm',values='rcept_dt',aggfunc='last').resample('ME').last()
    grid=pd.date_range(min(val.index.min(),me_index.min()),me_index.max(),freq='ME')
    global PUB, FYP; PUB=pub.reindex(grid).ffill().reindex(me_index)
    fyp=rn.pivot_table(index='avail',columns='nm',values='fy',aggfunc='last').resample('ME').last()
    FYP=fyp.reindex(grid).ffill().reindex(me_index)
    return val.reindex(grid).ffill().reindex(me_index)

s.load_data=a.load_data_local; s.load_rnd=load_rnd_custom; s.MCAP_TOP=.3
import os
if os.environ.get('EXTEND')=='1':   # extended market data through 2026-11-30
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import ext_loader
    s.load_data=lambda: ext_loader.build(a); s.T1=pd.Timestamp('2026-11-30')

import pickle
P=s.build_panels(); held=s.make_held_map(P)
orig=np.corrcoef; res={}
for sd in range(s0,s1+1):
    rng=np.random.default_rng(sd)
    def noisy(x,*k,**kw):
        c=orig(x,*k,**kw); e=rng.normal(0,1e-12,c.shape); return c*(1+(e+e.T)/2)
    s.np=type(np)('np_shim'); s.np.__dict__.update(np.__dict__); s.np.corrcoef=noisy
    res[sd]=s.build_clusters(P,held); print('seed',sd,'done',flush=True)
    pickle.dump(res,open(out,'wb'))
