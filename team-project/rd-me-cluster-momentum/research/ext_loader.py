import os
"""Extended market data through 2026-11-30 in the original package's panel format (names as columns).
Before each splice date the original package values are kept untouched."""
from pathlib import Path
import numpy as np, pandas as pd
W=Path(os.environ.get('QUANTIFI_ROOT', '../data/team_project')); PKG=W/'rdme_pkg'; EXT=W/'data_2010_20261124'
KRX=W/'backtests/repro_20261201/krx_daily_20260831_20261130.csv'
def build(a, report=None):
    s=a.s; L=a.load_data_local()
    codes=pd.read_csv(PKG/'data/universe_codes.csv',dtype=str); mp=dict(zip(codes.code6,codes.name))
    rd=lambda f:pd.read_csv(EXT/f,index_col=0,parse_dates=True).rename(columns=mp)
    px_ext=rd('수정주가(현금배당포함).csv'); me_ext=rd('시가총액(백만원)(일간, 1999~).csv'); dv_ext=rd('코스피코스닥_거래대금.csv')
    k=pd.read_csv(KRX,dtype={'code':str,'date':str}); k['date']=pd.to_datetime(k.date); k['nm']=k.code.map(mp)
    k=k.dropna(subset=['nm'])
    for c in ['close','mktcap','trdval']: k[c]=pd.to_numeric(k[c].astype(str).str.replace(',',''),errors='coerce')
    kc=k.pivot_table(index='date',columns='nm',values='close',aggfunc='last')
    km=k.pivot_table(index='date',columns='nm',values='mktcap',aggfunc='last')/1e6
    kv=k.pivot_table(index='date',columns='nm',values='trdval',aggfunc='last')
    cols=L['px_daily'].columns
    E1=pd.Timestamp('2026-11-03')
    # prices: package -> DataGuide ext -> KRX scaled to ext on the last ext day
    px=L['px_daily']; last=px.index.max()
    ext=px_ext.reindex(columns=cols).loc[(px_ext.index>last)&(px_ext.index<=E1)]
    scale=(px_ext.reindex(columns=cols).loc[E1]/kc.reindex(columns=cols).loc[E1])
    kpx=(kc.reindex(columns=cols).loc[kc.index>E1]*scale)
    px=pd.concat([px,ext,kpx]).sort_index()
    # market cap
    me_d=s.read_wide(PKG/'data/시가총액.csv'); lm=me_d.index.max()
    me_d=pd.concat([me_d,me_ext.reindex(columns=me_d.columns).loc[(me_ext.index>lm)&(me_ext.index<=E1)],km.reindex(columns=me_d.columns).loc[km.index>E1]]).sort_index()
    # ADV: package monthly through Aug-2026, then 20-day mean of daily value (ext, then KRX)
    dv=pd.concat([dv_ext.loc[dv_ext.index<=E1],kv.loc[kv.index>E1]]).sort_index()
    dv=dv.loc[:,~dv.columns.duplicated()]
    adv_new=dv.rolling(20,min_periods=15).mean().resample('ME').last()
    adv=L['adv']; adv=pd.concat([adv.loc[adv.index<=pd.Timestamp('2026-08-31')],adv_new.reindex(columns=adv.columns).loc[adv_new.index>pd.Timestamp('2026-08-31')]])
    px_old=s.read_wide(PKG/'data/수정주가_월간_2010_2015.csv')
    px_m=px.resample('ME').last().combine_first(px_old.resample('ME').last()).sort_index()
    if report is not None:
        # overlap check KRX vs ext on Sep-1..Nov-3 (ratio stability) and November jumps
        ov=kc.reindex(columns=cols).loc['2026-09-01':E1]; ex=px_ext.reindex(columns=cols).loc[ov.index]
        ratio=(ex/ov); rs=(ratio.max()/ratio.min()-1).dropna()
        nov=kpx.pct_change(fill_method=None).abs()
        report.update(scale_eq1=float(((scale-1).abs()<1e-6).mean()),ratio_unstable_gt1pct=int((rs>.01).sum()),
                      nov_jumps_gt40pct=sorted(set(nov.columns[(nov>.4).any()])), last_dates=dict(px=str(px.index.max().date()),me=str(me_d.index.max().date())))
    return dict(px_daily=px, px_m=px_m, me=me_d.resample('ME').last(), adv=adv)
