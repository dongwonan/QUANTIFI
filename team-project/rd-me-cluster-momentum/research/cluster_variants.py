"""Clusters from the original (unfiltered) universe; 12-month freshness applied only when choosing long/short names.
argv: variant seed outjson
 F1  = original 25%-screened records; cluster R&D mean (long/short gate) computed over FRESH pool members only
 F2  = original records; gate mean over the whole pool incl. stale values (original gate), candidates restricted to fresh
 F1b = no 25% screen (B1 records) + F1 rule
"""
import sys, importlib.util, unicodedata, json
from pathlib import Path
import numpy as np, pandas as pd
mode,arg,out=sys.argv[1],sys.argv[2],Path(sys.argv[3]); var='F1_rule'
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
pub=PUB.reindex(columns=P['cols']); fyp=FYP.reindex(columns=P['cols'])
fresh=pd.DataFrame({t:fyp.loc[t].ge(t.year-1 if t.month>=5 else t.year-2)&pub.loc[t].le(t) for t in fyp.index}).T
base=pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cons', 'base_labels.pkl'),'rb'))   # seed-0 Louvain labels; defines the candidate set
codes=pd.read_csv(D/'universe_codes.csv',dtype=str); n2c=dict(zip(codes.name,codes.code6))
def ind_table(path,skip_name_row=False):
    f=pd.read_csv(path,index_col=0,dtype=str,encoding='utf-8-sig')
    if skip_name_row: f=f.iloc[1:]
    f.index=pd.to_datetime(f.index); f.columns=[c[1:] if c.startswith('A') and len(c)==7 else c for c in f.columns]
    return f.sort_index()
if mode=='wics': IND=ind_table('/mnt/user-data/uploads/Quantifi/데이터/WICS_중분류_20100131_20261118/WICS_중분류_코드_20100131_20261118.csv')
if mode=='fics': IND=ind_table(PKG/'data/FICS27_산업분류_industry27.csv',skip_name_row=True)
if mode=='cons': CONS=pickle.load(open(arg,'rb'))
if mode=='ens': RUNS=list(pickle.load(open(arg,'rb')).values())
cover=[]
def labels_at(t):
    idx=base[t].dropna().index
    if mode=='louvain': return base[t].dropna()
    if mode in ('none','none_med'): return pd.Series(0,index=idx)
    if mode=='cons': return CONS[t].reindex(idx)
    if mode=='ens': return base[t].dropna()
    row=IND.loc[:t].iloc[-1]                       # latest classification known at t
    lab=pd.Series([row.get(n2c.get(n),np.nan) for n in idx],index=idx)
    cover.append(lab.notna().mean()); return lab
n=s.N_LEG; prev_w=None; rows=[]; sel={}; dates=sorted(base)
for t,nxt in zip(dates[:-1],dates[1:]):
    lab=labels_at(t).dropna(); mom=P['mom'].loc[t,lab.index].astype(float)
    signal=(s.W_OWN*mom.rank(pct=True)+s.W_GRP*mom.groupby(lab).transform('mean').rank(pct=True))/(s.W_OWN+s.W_GRP)
    tv=P['adv'].loc[t].dropna(); liquid=tv[tv>tv.quantile(s.LIQ_CUT)].index
    rd=P['rd_me'].loc[t]
    pool=rd[held[t].fillna(False)&rd.index.isin(liquid)&rd.notna()&np.isfinite(rd)&(rd>0)]
    if len(pool)<60: continue
    weak=(signal.reindex(pool.index)<=signal.reindex(pool.index).quantile(s.SHORT_SCR)).fillna(False)
    pl=lab.reindex(pool.index); pool=pool[pl.notna()]; pl=pl.dropna()
    amt=P['rnd'].loc[t].reindex(pool.index); fr=fresh.loc[t].reindex(pool.index).fillna(False)
    if mode=='none':      # no absolute-R&D gate: long = top rd_me, short = weak momentum & bottom rd_me
        L=pool[fr]; S=pool[weak.reindex(pool.index).fillna(False)&fr]
    else:
        cut=amt.where(fr).groupby(pl).transform('median' if mode=='none_med' else 'mean')
        L=pool[(amt>cut).fillna(False)&fr]; S=pool[weak.reindex(pool.index).fillna(False)&(amt<cut).fillna(False)&fr]
    if mode=='ens':
        ws=[]
        for run in RUNS:
            lb=run[t].dropna(); mo=P['mom'].loc[t,lb.index].astype(float)
            sg=(s.W_OWN*mo.rank(pct=True)+s.W_GRP*mo.groupby(lb).transform('mean').rank(pct=True))/(s.W_OWN+s.W_GRP)
            pool2=pool; wk=(sg.reindex(pool2.index)<=sg.reindex(pool2.index).quantile(s.SHORT_SCR)).fillna(False)
            p2=lb.reindex(pool2.index); pool2=pool2[p2.notna()]; p2=p2.dropna()
            a2=P['rnd'].loc[t].reindex(pool2.index); f2=fresh.loc[t].reindex(pool2.index).fillna(False)
            c2=a2.where(f2).groupby(p2).transform('mean')
            L2=pool2[(a2>c2).fillna(False)&f2]; S2=pool2[wk.reindex(pool2.index).fillna(False)&(a2<c2).fillna(False)&f2]
            if len(L2)<n or len(S2)<n: continue
            l2=L2.nlargest(n).index; s2=S2.drop(index=l2,errors='ignore').nsmallest(n).index
            if len(s2)<n: continue
            ws.append(pd.concat([pd.Series(1/n,index=l2),pd.Series(-1/n,index=s2)]))
        if not ws: continue
        w=pd.concat(ws,axis=1).fillna(0).mean(axis=1); w=w[w!=0]
        ln=w[w>0].index; sn=w[w<0].index
    else:
        if len(L)<n or len(S)<n: continue
        ln=L.nlargest(n).index; sn=S.drop(index=ln,errors='ignore').nsmallest(n).index
        if len(sn)<n: continue
        w=pd.concat([pd.Series(1/n,index=ln),pd.Series(-1/n,index=sn)])
    wi=w.index.union(prev_w.index) if prev_w is not None else w.index
    prev=prev_w.reindex(wi,fill_value=0) if prev_w is not None else 0
    turn=(w.reindex(wi,fill_value=0)-prev).abs().sum()/2
    r=P['ret'].loc[nxt].reindex(w.index); gross=(w*r).sum(skipna=True); prev_w=(w*(1+r.fillna(0)))/(1+gross)
    rows.append(dict(date=nxt,gross=gross,turnover=turn,groups=int(pl.nunique())))
    sel[str(t.date())]=dict(long={k:float(w[k]) for k in ln},short={k:float(w[k]) for k in sn})
bt=pd.DataFrame(rows).set_index('date'); bt['net']=bt.gross-bt.turnover*s.TC_BP/1e4-s.BORROW_BP/1e4/12
r=bt.net
out.write_text(json.dumps(dict(mode=mode,arg=arg,net=[float(x) for x in r],dates=[str(x.date()) for x in r.index],turnover=float(bt.turnover.mean()),
    groups=float(bt.groups.mean()),coverage=float(np.mean(cover)) if cover else 1.0,sel=sel),ensure_ascii=False))
print(mode,arg,len(r),f"SR={r.mean()/r.std()*12**.5:.3f} groups={bt.groups.mean():.1f} cover={np.mean(cover) if cover else 1:.3f}",flush=True)
