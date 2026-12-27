"""Clusters from the original (unfiltered) universe; 12-month freshness applied only when choosing long/short names.
argv: variant seed outjson
 F1  = original 25%-screened records; cluster R&D mean (long/short gate) computed over FRESH pool members only
 F2  = original records; gate mean over the whole pool incl. stale values (original gate), candidates restricted to fresh
 F1b = no 25% screen (B1 records) + F1 rule
"""
import sys, importlib.util, unicodedata, json
from pathlib import Path
import numpy as np, pandas as pd
var,seed,out=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3])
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
if seed:
    orig=np.corrcoef; rng=np.random.default_rng(seed)
    def noisy(x,*k,**kw):
        c=orig(x,*k,**kw); e=rng.normal(0,1e-12,c.shape); return c*(1+(e+e.T)/2)
    s.np=type(np)('np_shim'); s.np.__dict__.update(np.__dict__); s.np.corrcoef=noisy
P=s.build_panels(); held=s.make_held_map(P); labels=s.build_clusters(P,held)   # clusters untouched
pub=PUB.reindex(columns=P['cols'])
suf=var.rsplit('_',1)[-1] if '_' in var else ''
if suf=='rule':
    # statutory rule: from end-May the previous fiscal year's report is required; Jan-Apr the one before is accepted
    fyp=FYP.reindex(columns=P['cols'])
    fresh=pd.DataFrame({t:fyp.loc[t].ge(t.year-1 if t.month>=5 else t.year-2)&pub.loc[t].le(t) for t in fyp.index}).T
else:
    WIN=int(suf) if suf.isdigit() else 12
    fresh=pd.DataFrame({t:pub.loc[t].gt(t-pd.DateOffset(months=WIN))&pub.loc[t].le(t) for t in pub.index}).T
if var=='X': fresh[:]=True   # self-check: must reproduce the original A run

# copy of the adapter's backtest (mean gate) with freshness applied at selection only
n=s.N_LEG; prev_w=None; rows=[]; dates=sorted(labels)
for t,nxt in zip(dates[:-1],dates[1:]):
    lab=labels[t].dropna(); mom=P['mom'].loc[t,lab.index].astype(float)
    signal=(s.W_OWN*mom.rank(pct=True)+s.W_GRP*mom.groupby(lab).transform('mean').rank(pct=True))/(s.W_OWN+s.W_GRP)
    tv=P['adv'].loc[t].dropna(); liquid=tv[tv>tv.quantile(s.LIQ_CUT)].index
    rd=P['rd_me'].loc[t]
    pool=rd[held[t].fillna(False)&rd.index.isin(liquid)&rd.notna()&np.isfinite(rd)&(rd>0)]
    if len(pool)<60: continue
    weak=(signal.reindex(pool.index)<=signal.reindex(pool.index).quantile(s.SHORT_SCR)).fillna(False)   # momentum rank over the original pool
    pl=lab.reindex(pool.index); pool=pool[pl.notna()]; pl=pl.dropna()
    amt=P['rnd'].loc[t].reindex(pool.index); fr=fresh.loc[t].reindex(pool.index).fillna(False)
    if var in ('F2','X','F2_15'): cut=amt.groupby(pl).transform('mean')
    else:         cut=amt.where(fr).groupby(pl).transform('mean')
    L=pool[(amt>cut).fillna(False)&fr]; S=pool[weak.reindex(pool.index).fillna(False)&(amt<cut).fillna(False)&fr]
    if len(L)<n or len(S)<n: continue
    ln=L.nlargest(n).index; sn=S.drop(index=ln,errors='ignore').nsmallest(n).index
    if len(sn)<n: continue
    w=pd.concat([pd.Series(1/n,index=ln),pd.Series(-1/n,index=sn)])
    wi=w.index.union(prev_w.index) if prev_w is not None else w.index
    prev=prev_w.reindex(wi,fill_value=0) if prev_w is not None else 0
    turn=(w.reindex(wi,fill_value=0)-prev).abs().sum()/2
    r=P['ret'].loc[nxt].reindex(w.index); gross=(w*r).sum(skipna=True); prev_w=(w*(1+r.fillna(0)))/(1+gross)
    assert fresh.loc[t,w.index].all()
    rows.append(dict(date=nxt,gross=gross,turnover=turn,nL=len(L),nS=len(S)))
bt=pd.DataFrame(rows).set_index('date'); bt['net']=bt.gross-bt.turnover*s.TC_BP/1e4-s.BORROW_BP/1e4/12
r=bt.net
out.write_text(json.dumps(dict(variant=var,seed=seed,months=len(r),net=[float(x) for x in r],dates=[str(x.date()) for x in r.index],
    avg_long_cand=float(bt.nL.mean()),avg_short_cand=float(bt.nS.mean()),min_short_cand=int(bt.nS.min()))))
print(var,seed,len(r),f"SR={r.mean()/r.std()*12**.5:.3f} Lcand={bt.nL.mean():.0f} Scand={bt.nS.mean():.0f}",flush=True)
