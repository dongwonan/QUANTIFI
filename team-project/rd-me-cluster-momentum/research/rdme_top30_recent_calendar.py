"""Continuous-calendar top30%-size and recent12m R&D comparison.

Original frozen 133-month model conventions; no actual orders. Insufficient
candidates are never silently dropped: either exit both legs to zero-yield cash
and pay original turnover costs, or use equal counts min(30,n_long,n_short).
Original unlimited execution/short borrowing, ADV20 proxy/lower10% screen,
1% monthly winsorization, 50bp*half-L1 turnover, annual3% short cost retained.
"""
from pathlib import Path
import importlib.util
import unicodedata
import os
os.environ.setdefault('MPLCONFIGDIR',os.path.join(os.path.expanduser('~'), '.cache', 'mpl'))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rdme_original_age_control as c

ROOT=c.ROOT;OUT=ROOT/'backtests/repro_20261201/out/rdme_top30_recent_calendar_20261201'

def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n')

def candidates(P,held,labels,t):
    if t not in labels:return None,None,0
    lab=labels[t].dropna();m=P['mom'].loc[t,lab.index].astype(float)
    grp=m.groupby(lab).transform('mean');signal=(2*m.rank(pct=True)+grp.rank(pct=True))/3
    tv=P['adv'].loc[t].dropna();liquid=tv[tv>tv.quantile(.1)].index
    v=P['rd_me'].loc[t]
    pool=v[held[t].fillna(False)&v.index.isin(liquid)&v.notna()&np.isfinite(v)&v.gt(0)]
    weak=signal.reindex(pool.index).le(signal.reindex(pool.index).quantile(.5)).fillna(False)
    lb=lab.reindex(pool.index);pool=pool[lb.notna()];lb=lb.dropna()
    amt=P['rnd'].loc[t].reindex(pool.index);mean=amt.groupby(lb).transform('mean')
    return pool[amt.gt(mean)],pool[weak.reindex(pool.index).fillna(False)&amt.lt(mean)],len(pool)

def simulate(P,signal,dates):
    previous=pd.Series(dtype=float);rows=[]
    for t,nxt in zip(dates[:-1],dates[1:]):
        w=signal.get(t,pd.Series(dtype=float))
        index=w.index.union(previous.index);delta=w.reindex(index,fill_value=0)-previous.reindex(index,fill_value=0)
        turn=float(delta.abs().sum()/2);r=P['ret'].loc[nxt].reindex(w.index)
        gross=float((w*r).sum(skipna=True));short=float(-w.clip(upper=0).sum())
        cost=turn*.005;borrow=short*.03/12;net=gross-cost-borrow
        assert net>-1
        previous=w*(1+r.fillna(0))/(1+gross)
        rows.append(dict(date=nxt,formation=t,net=net,gross=gross,trading_cost=cost,borrow=borrow,
            names_per_leg=int(w.gt(0).sum()),gross_exposure=float(w.abs().sum()),net_exposure=float(w.sum()),
            missing_return_exposure=float(w[r.isna()].abs().sum())))
    return pd.DataFrame(rows).set_index('date')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Existing result retained')
    path=next(p for p in c.PKG.glob('rd_me_MST_*.py') if '중위값' in unicodedata.normalize('NFC',p.name))
    spec=importlib.util.spec_from_file_location('calendar_adapter',path);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    a.s.load_data=a.load_data_local;a.s.load_rnd=a.load_rnd_local;a.s.MCAP_TOP=.3
    print('Loading original data',flush=True);base=a.s.build_panels();orig=a.s.make_held_map(base)
    pub=c.publication_panel(base['me'].index).reindex(columns=base['cols'])
    fresh=pd.DataFrame({t:pub.loc[t].gt(t-pd.DateOffset(months=12))&pub.loc[t].le(t) for t in pub.index}).T
    dates=base['me'].index[(base['me'].index>=a.s.T0)&(base['me'].index<=a.s.T1)]
    results={};audits=[];selections=[];error=None
    for recent in [False,True]:
        P=base.copy();held=orig
        if recent:
            P['rnd']=base['rnd'].where(fresh);P['rd_me']=base['rd_me'].where(fresh)
            held={t:v&fresh.loc[t].reindex(v.index).fillna(False) for t,v in orig.items()}
        print('Building clusters recent=',recent,flush=True);labs=a.s.build_clusters(P,held)
        modes=['strict30_cash','available_equal_count'] if recent else ['original_unlimited']
        for mode in modes:
            signals={}
            for t in dates[:-1]:
                L,S,size=candidates(P,held,labs,t)
                n=min(30,len(L),len(S)) if L is not None and S is not None else 0
                use=n if mode=='available_equal_count' else (30 if n==30 else 0)
                w=pd.Series(dtype=float)
                if use:
                    ln=L.nlargest(use).index;sn=S.drop(index=ln,errors='ignore').nsmallest(use).index
                    assert len(sn)==len(ln)==use
                    w=pd.concat([pd.Series(1/use,index=ln),pd.Series(-1/use,index=sn)])
                    if recent:assert fresh.loc[t,w.index].all()
                    for name,weight in w.items():selections.append(dict(strategy=mode,date=t,name=name,weight=weight,publication=pub.at[t,name]))
                signals[t]=w
                audits.append(dict(strategy=mode,formation=t,long_candidates=len(L) if L is not None else 0,
                    short_candidates=len(S) if S is not None else 0,universe=size,names_per_leg=use,
                    reason='candidate_shortfall' if use<30 else 'full30'))
            bt=simulate(P,signals,dates);results[mode]=bt
            bt.to_json(OUT/f'{mode}.json',orient='table',date_format='iso',double_precision=15)
            if not recent:
                old=pd.read_csv(c.PKG/'rd_me_MST_mean_백테스트_월별.csv',index_col=0,parse_dates=True)
                assert bt.index.equals(old.index)
                error=float((bt.net-old.net).abs().max());assert error<1e-10
    rows=[]
    for mode,f in results.items():
        rows.append(dict(strategy=mode,**c.metrics(f.net),cash_months=int(f.names_per_leg.eq(0).sum()),
            reduced_count_months=int(f.names_per_leg.between(1,29).sum()),min_active_names_per_leg=int(f.loc[f.names_per_leg.gt(0),'names_per_leg'].min()),
            average_trading_cost_monthly_pct=float(f.trading_cost.mean()*100),average_borrow_monthly_pct=float(f.borrow.mean()*100)))
    shortages=[r for r in audits if r['strategy']=='strict30_cash' and r['names_per_leg']==0]
    dump('candidate_counts.json',audits);dump('shortfall_months.json',shortages);dump('selections.json',selections)
    summary={'metrics':rows,'original_reproduction_max_error':error,'months':len(dates)-1,
        'settings':{'universe':'quarterly original top30% before age intersection','publication_age_months':12,
            'freshness_applied_before_clustering':True,'cash_yield':0,'liquidity':'ADV20 proxy lower10% exclusion',
            'costs':'original turnover*50bp, annual3% on short leg, including cash exits/reentries',
            'returns':'original1% cross-sectional monthly winsorization'},
        'limitations':['Original unconstrained execution and borrow inventory assumption; no ADV participation cap in this controlled model.',
            'Legacy extraction/unit, name-mapping and delisting-return omissions remain.',
            'Not full GitHub139-month reproduction; local shared133months through Feb2026.'], 'orders_submitted':0}
    dump('summary.json',summary)
    nav=pd.DataFrame({k:(1+v.net).cumprod() for k,v in results.items()})
    nav=pd.concat([pd.DataFrame(1.,index=[dates[0]],columns=nav.columns),nav]);nav.to_json(OUT/'nav.json',orient='table',date_format='iso',double_precision=15)
    nav.plot(figsize=(11,5),title='Top30% universe: recent12-month publication on continuous calendar');plt.grid(alpha=.2);plt.ylabel('Net NAV, initial=1');plt.tight_layout();plt.savefig(OUT/'comparison.png',dpi=160);plt.close()
    labels={'original_unlimited':'시총상위30%·공시일제한없음','strict30_cash':'시총상위30%·최근1년·30개부족시현금','available_equal_count':'시총상위30%·최근1년·가능한수만큼편입'}
    v=pd.DataFrame(rows);v['strategy']=v.strategy.map(labels);v=v[['strategy','months','cagr_pct','vol_pct','sharpe','mdd_pct','cash_months','reduced_count_months']].rename(columns={'strategy':'조건','months':'개월','cagr_pct':'연복리(%)','vol_pct':'연변동성(%)','sharpe':'샤프','mdd_pct':'월말MDD(%)','cash_months':'현금대기개월','reduced_count_months':'30개미만편입개월'})
    report='<!doctype html><html lang="ko"><meta charset="utf-8"><title>시총상위30%+최근1년 공시</title><style>body{font-family:Arial;max-width:1250px;margin:30px auto;line-height:1.65}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}</style><h1>시총 상위30% + 최근1년 공시</h1><p>2015년2월~2026년2월, 연속133개월. 원본 조건을 고정하고 후보부족 월도 포함했습니다. 엄격30개 방식은 한쪽이라도30개 미만이면 양쪽을 청산해 현금대기(이자0)하며 청산·재진입 비용을 반영합니다. 가변종목수 방식은 양쪽 후보 수의 최솟값(최대30)을 같은 수로 편입합니다.</p>'
    report+=v.to_html(index=False,float_format=lambda x:f'{x:,.3f}')+'<img src="comparison.png"><h2>후보 부족 형성월</h2>'+pd.DataFrame(shortages).to_html(index=False)
    report+='<p>월별1% 윈저라이즈, 편도25bp에 해당하는 원본 회전율 비용 및 대차 연3% 가정. 실제 주문한도·대주재고·담보는 미검증입니다. 기존 R&D 파싱·단위·상장폐지 결측 문제도 남아 있어 연구용 통제 비교입니다.</p></html>'
    (OUT/'report.html').write_text(report);print(json.dumps(summary,ensure_ascii=False,indent=2,default=str),flush=True)

if __name__=='__main__':run()
