"""Point-in-time, conservatively screened annual R&D / three-year comparison.

Formation Jan2015..Jan2026; returns Feb2015..Feb2026 (frozen original panel).
Quarterly top30% universe, lower10% ADV20 screen, MST104w/min80, Louvain0.
Latest report must be within12 calendar months; component annual records must
all already be available under receipt+MonthEnd(1). Three consecutive FYs,
no zero imputation/fallback, latest invalid record blocks the issuer.
Each leg independently holds up to30 names, total long100%/short100% if both
sides exist. Initial equity100m. Main results enforce one-session10% ADV20 on
actual orders, costs25bp per traded won (aggregate tax/fee/slippage assumption),
short borrow3%/year, fractional shares. Original unlimited-execution sensitivity
is explicitly separate. No actual trading or authentication.
"""
from pathlib import Path
import importlib.util
import unicodedata
import hashlib
import json
import os
os.environ.setdefault('MPLCONFIGDIR',os.path.join(os.path.expanduser('~'), '.cache', 'mpl'))
import numpy as np
import pandas as pd
import networkx as nx
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rdme_original_age_control as old
import rdme_top30_recent_calendar as calendar_model

ROOT=old.ROOT;DATA=old.PKG/'data'
OUT=ROOT/'backtests/repro_20261201/out/rdme_multiyear_screened_20261201'
SEED=0;RELATIVE_TOLERANCE=.25;REVIEW_RATIO_PCT=100.;CAPITAL=100_000_000.
WEIGHTS=np.array([.5,.3,.2])  # newest FY first

def dump(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n')

def screened_records():
    """Never rescale a suspicious amount merely to improve its consistency."""
    rn=pd.read_parquet(DATA/'rnd_merged.parquet').copy()
    sales=pd.read_csv(DATA/'매출액.csv',dtype=str,low_memory=False)
    sales['code6']=sales['코드'].str[1:]
    sy=sales.set_index('code6').iloc[:,6:-1];sy=sy.loc[~sy.index.duplicated()].T
    sy.index=pd.to_datetime(sy.index,errors='coerce');sy=sy[sy.index.notna()]
    sy=sy.apply(lambda s:pd.to_numeric(s.str.replace(',',''),errors='coerce'))*1000
    sy=sy.resample('YE').last();sy.index=sy.index.year
    rn['sales_won']=[sy.at[int(f),t] if t in sy and int(f) in sy.index else np.nan for t,f in zip(rn.ticker,rn.fy)]
    rn['implied_ratio_pct']=rn.rnd_won/rn.sales_won*100
    rn['ratio_relative_error']=(rn.implied_ratio_pct/rn.ratio-1).abs()
    rn['rcept_dt']=pd.to_datetime(rn.rcept_dt,errors='coerce')
    rn['avail']=rn.rcept_dt+pd.offsets.MonthEnd(1)
    codes=pd.read_csv(DATA/'universe_codes.csv',dtype=str)
    mapping=dict(zip(codes.code6,codes.name));rn['nm']=rn.ticker.map(mapping)
    reasons=[]
    for r in rn.itertuples():
        why=[]
        if not np.isfinite(r.rnd_won) or r.rnd_won<=0:why.append('nonpositive_or_missing_R&D')
        if not np.isfinite(r.sales_won) or r.sales_won<=0:why.append('unverifiable_nonpositive_or_missing_sales')
        if not np.isfinite(r.ratio) or r.ratio<=0:why.append('unverifiable_nonpositive_or_missing_disclosed_ratio')
        if pd.isna(r.rcept_dt) or r.fy>r.rcept_dt.year:why.append('invalid_publication_or_fiscal_year')
        if np.isfinite(r.ratio_relative_error) and r.ratio_relative_error>RELATIVE_TOLERANCE:why.append('sales_ratio_mismatch_over25pct')
        if r.ratio>REVIEW_RATIO_PCT or r.implied_ratio_pct>REVIEW_RATIO_PCT:
            why.append('manual_review_R&D_over100pct_sales_not_proven_error')
        if np.isfinite(r.ratio) and r.ratio>100 and any(
                np.isclose(r.ratio,r.rnd_won/unit,rtol=1e-10,atol=1e-6)
                for unit in [1e3,1e6,1e9,1e12]):
            why.append('manual_review_amount_repeated_in_percent_field')
        reasons.append(why)
    rn['quality_reasons']=reasons;rn['quality_ok']=rn.quality_reasons.map(len).eq(0)
    counts={k:sum(k in x for x in reasons) for k in sorted({v for xs in reasons for v in xs})}
    dump('record_quality_audit.json',rn.to_dict('records'))
    dump('record_quality_summary.json',dict(total=len(rn),accepted=int(rn.quality_ok.sum()),
        quarantined=int((~rn.quality_ok).sum()),overlapping_reason_counts=counts,
        rules={'relative_ratio_tolerance':RELATIVE_TOLERANCE,'manual_review_ratio_pct':REVIEW_RATIO_PCT},
        caveat='Arithmetic screening, not full raw-report/unit/scope verification. Large real R&D intensities can enter manual-review quarantine.'))
    print('Quality screening',len(rn),'records;',int(rn.quality_ok.sum()),'accepted',flush=True)
    return rn

def build_panels(base,rn):
    names=base['cols'];dates=base['me'].index
    amounts={k:pd.DataFrame(np.nan,index=dates,columns=names) for k in ['latest','mean3','weighted3']}
    pub=pd.DataFrame(pd.NaT,index=dates,columns=names,dtype='datetime64[ns]')
    valid=pd.DataFrame(False,index=dates,columns=names);common=valid.copy()
    audit=[]
    for t in dates[(dates>=pd.Timestamp('2015-01-31'))]:
        known=rn[rn.avail.le(t)&rn.nm.isin(names)].sort_values(['nm','fy','rcept_dt'])
        known=known.drop_duplicates(['nm','fy'],keep='last')
        latest=known.groupby('nm',sort=False).tail(1).set_index('nm')
        index=latest.index
        pub.loc[t,index]=latest.rcept_dt.to_numpy()
        fresh=latest.rcept_dt.gt(t-pd.DateOffset(months=12)) & latest.quality_ok
        selected=index[fresh]
        valid.loc[t,selected]=True
        amounts['latest'].loc[t,selected]=latest.loc[selected,'rnd_won'].to_numpy()
        lookup=known.set_index(['nm','fy'])
        previous=[]
        for lag in [1,2]:
            keys=pd.MultiIndex.from_arrays([index,latest.fy.to_numpy()-lag],names=['nm','fy'])
            oldyear=lookup.reindex(keys).copy();oldyear.index=index
            previous.append(oldyear)
        y1,y2=previous
        good=fresh & y1.quality_ok.fillna(False).astype(bool) & y2.quality_ok.fillna(False).astype(bool)
        use=index[good]
        common.loc[t,use]=True
        values=np.column_stack([latest.loc[use,'rnd_won'],y1.loc[use,'rnd_won'],y2.loc[use,'rnd_won']]).astype(float)
        amounts['mean3'].loc[t,use]=values.mean(axis=1)
        amounts['weighted3'].loc[t,use]=values@WEIGHTS
        for i,name in enumerate(use):
            years=[int(latest.at[name,'fy'])-j for j in range(3)]
            receipts=[latest.at[name,'rcept_dt'],y1.at[name,'rcept_dt'],y2.at[name,'rcept_dt']]
            available=[latest.at[name,'avail'],y1.at[name,'avail'],y2.at[name,'avail']]
            assert all(x<=t for x in receipts+available)
            audit.append(dict(formation=t,name=name,newest_fy=years[0],latest_publication=receipts[0],
                component_years=years,component_amounts_won=values[i].tolist(),
                component_publications=receipts,component_available_dates=available))
    dump('three_year_component_audit.json',audit)
    return amounts,pub,valid,common

def simulate(P,signals,dates,capacity=True,raw=False,cost_scale=1.):
    previous=pd.Series(0.,index=P['cols']);equity=CAPITAL;rows=[];unfilled=[]
    for t,nxt in zip(dates[:-1],dates[1:]):
        target=signals.get(t,pd.Series(dtype=float)).reindex(P['cols'],fill_value=0.)
        desired=target-previous
        limit=(P['adv'].loc[t]*1e8*.1/equity).reindex(previous.index).fillna(0.).clip(lower=0)
        delta=desired.clip(lower=-limit,upper=limit) if capacity else desired
        w=previous+delta
        if capacity:
            assert delta.abs().le(limit+1e-9).all()
            missed=(desired-delta).abs()
            if missed.sum()>1e-8:unfilled.append(dict(formation=t,unfilled_won=float(missed.sum()*equity),names=int(missed.gt(1e-8).sum())))
        ret=P['raw_ret' if raw else 'ret'].loc[nxt].reindex(w.index)
        gross=float((w*ret.fillna(0.)).sum());cost=float(delta.abs().sum()*.0025*cost_scale)
        borrow=float(-w.clip(upper=0).sum()*.03/12);net=gross-cost-borrow
        assert net>-1,'Portfolio equity exhausted'
        rows.append(dict(date=nxt,formation=t,net=net,gross=gross,cost=cost,borrow=borrow,
            gross_exposure=float(w.abs().sum()),net_exposure=float(w.sum()),
            long_names=int(w.gt(1e-9).sum()),short_names=int(w.lt(-1e-9).sum()),
            missing_return_exposure=float(w[ret.isna()].abs().sum()),equity=equity*(1+net)))
        previous=w*(1+ret.fillna(0.))/(1+(net if capacity else gross));equity*=1+net
    return pd.DataFrame(rows).set_index('date'),unfilled

def make_signal(P,held,labels,t,n=30):
    L,S,pool=calendar_model.candidates(P,held,labels,t)
    nl=min(n,len(L)) if L is not None else 0;ns=min(n,len(S)) if S is not None else 0
    if nl==0 or ns==0:return pd.Series(dtype=float),dict(long_candidates=nl,short_candidates=ns,pool=pool)
    ln=L.nlargest(nl).index;sn=S.drop(index=ln,errors='ignore').nsmallest(ns).index
    assert len(sn)==ns and set(ln).isdisjoint(sn)
    return pd.concat([pd.Series(1/nl,index=ln),pd.Series(-1/ns,index=sn)]),dict(long_candidates=len(L),short_candidates=len(S),pool=pool)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Completed output retained')
    rn=screened_records()
    path=next(p for p in old.PKG.glob('rd_me_MST_*.py') if '중위값' in unicodedata.normalize('NFC',p.name))
    spec=importlib.util.spec_from_file_location('multiyear_adapter',path);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    print('Loading frozen market history',flush=True)
    market=a.load_data_local();a.s.load_data=lambda:market;a.s.load_rnd=a.load_rnd_local;a.s.MCAP_TOP=.3
    base=a.s.build_panels()
    base['raw_ret']=market['px_m'].pct_change(fill_method=None).reindex(columns=base['cols'])
    amounts,pub,valid,common=build_panels(base,rn)
    dates=base['me'].index[(base['me'].index>=a.s.T0)&(base['me'].index<=a.s.T1)]
    held_orig=a.s.make_held_map(base)
    cohorts={'latest_full':valid,'common3':common};labels={};helds={}
    for cohort,mask in cohorts.items():
        helds[cohort]={t:v&mask.loc[t].reindex(v.index).fillna(False) for t,v in held_orig.items()}
        temp=base.copy();temp['rnd']=amounts['latest'].where(mask);temp['rd_me']=temp['rnd']/(base['me']*1e6)
        print('Rebuilding price clusters:',cohort,flush=True)
        labels[cohort]=a.s.build_clusters(temp,helds[cohort])
        for t,lab in labels[cohort].items():assert mask.loc[t,lab.index].all()
    cases={'latest_full':('latest','latest_full'),'latest_common3':('latest','common3'),
           'mean3_common':('mean3','common3'),'weighted3_common':('weighted3','common3')}
    targets={};panels={};holdings=[];counts=[];qtargets={};sensitivity_targets={}
    for case,(method,cohort) in cases.items():
        P=base.copy();P['rnd']=amounts[method].where(cohorts[cohort]);P['rd_me']=P['rnd']/(base['me']*1e6)
        panels[case]=P;targets[case]={}
        for t in dates[:-1]:
            w,info=make_signal(P,helds[cohort],labels[cohort],t)
            targets[case][t]=w
            if len(w):
                assert np.isclose(w.clip(lower=0).sum(),1) and np.isclose(w.clip(upper=0).sum(),-1)
                assert (pub.loc[t,w.index]>t-pd.DateOffset(months=12)).all()
                assert rn.quality_ok.dtype==bool
            counts.append(dict(strategy=case,formation=t,quality_eligible=int(cohorts[cohort].loc[t].sum()),
                cluster_universe=len(labels[cohort].get(t,[])),long_names=int(w.gt(0).sum()),short_names=int(w.lt(0).sum()),**info))
            for name,weight in w.items():
                holdings.append(dict(strategy=case,formation=t,name=name,weight=weight,publication=pub.at[t,name],
                                     rnd_input_won=P['rnd'].at[t,name],rd_me=P['rd_me'].at[t,name]))
            if cohort=='common3':
                for n in [20,40]:
                    sensitivity_targets.setdefault((case,n),{})[t]=make_signal(P,helds[cohort],labels[cohort],t,n)[0]
                if t in labels[cohort]:
                    names=labels[cohort][t].index
                    rd=P['rd_me'].loc[t,names].dropna()
                    rank=rd.rank(method='first',pct=True)
                    for q in range(1,6):
                        ns=rank.index[rank.gt((q-1)/5)&rank.le(q/5)]
                        if len(ns):qtargets.setdefault((case,q),{})[t]=pd.Series(1/len(ns),index=ns)
        print(case,'signals generated',flush=True)
    metrics=[];frames={};navs={};unfilled={};sensitivity=[];subs=[];annual=[]
    for case,ts in targets.items():
        f,uf=simulate(panels[case],ts,dates);frames[case]=f;unfilled[case]=uf;navs[case]=(1+f.net).cumprod()
        detail=pd.DataFrame([x for x in counts if x['strategy']==case])
        metrics.append(dict(strategy=case,**old.metrics(f.net),gross_cagr_pct=old.metrics(f.gross)['cagr_pct'],
            cash_target_months=int(detail.long_names.eq(0).sum()),
            mean_long_target_names=float(detail.long_names.mean()),mean_short_target_names=float(detail.short_names.mean()),
            avg_gross_pct=float(f.gross_exposure.mean()*100),avg_net_pct=float(f.net_exposure.mean()*100),
            missing_return_months=int(f.missing_return_exposure.gt(1e-8).sum()),liquidity_limited_months=len(uf)))
        f.to_json(OUT/f'monthly_{case}.json',orient='table',date_format='iso',double_precision=15)
        for cap,raw,cs in [(False,False,1.),(True,True,1.),(True,False,.8),(True,False,1.2)]:
            z,_=simulate(panels[case],ts,dates,capacity=cap,raw=raw,cost_scale=cs)
            sensitivity.append(dict(strategy=case,ADV_capacity=cap,raw_returns=raw,roundtrip_cost_bp=50*cs,**old.metrics(z.net)))
        for start,end in [('2015','2019'),('2020','2022'),('2023','2026')]:
            z=f.net.loc[start:end];subs.append(dict(strategy=case,period=start+'-'+end,**old.metrics(z)))
        for year,z in f.net.groupby(f.index.year):annual.append(dict(strategy=case,year=year,return_pct=((1+z).prod()-1)*100))
    for (case,n),ts in sensitivity_targets.items():
        f,_=simulate(panels[case],ts,dates)
        sensitivity.append(dict(strategy=case,ADV_capacity=True,raw_returns=False,roundtrip_cost_bp=50,holding_limit=n,**old.metrics(f.net)))
    benchmark_path=ROOT/'isoos_20261125/_prep/cache/kospi200.csv'
    bm=pd.read_csv(benchmark_path,index_col=0,parse_dates=True).iloc[:,0].resample('ME').last().pct_change(fill_method=None).reindex(dates[1:])
    assert bm.notna().all();navs['KOSPI200']=(1+bm).cumprod()
    bm_metrics=old.metrics(bm)
    nav=pd.DataFrame(navs);nav=pd.concat([pd.DataFrame(1.,index=[dates[0]],columns=nav.columns),nav])
    nav.to_json(OUT/'nav.json',orient='table',date_format='iso',double_precision=15)
    names={'latest_full':'Annual, all valid latest','latest_common3':'Annual, common3-year cohort',
           'mean3_common':'3-year equal mean','weighted3_common':'3-year weighted50/30/20','KOSPI200':'KOSPI200 price'}
    fig,ax=plt.subplots(figsize=(11,5))
    for key in nav:ax.plot(nav.index,nav[key],label=names[key])
    ax.legend();ax.grid(alpha=.2);ax.set(title='Screened R&D: same recent-publication rule, net NAV',ylabel='NAV, initial=1')
    fig.tight_layout();fig.savefig(OUT/'nav_comparison.png',dpi=160);plt.close(fig)
    qrows=[];qnavs={};fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
    common_cases=['latest_common3','mean3_common','weighted3_common']
    for ax,case in zip(axes,common_cases):
        for q in range(1,6):
            f,_=simulate(panels[case],qtargets.get((case,q),{}),dates)
            qrows.append(dict(strategy=case,quantile=q,**old.metrics(f.net)))
            n=pd.concat([pd.Series([1.],index=[dates[0]]),(1+f.net).cumprod()]);qnavs[f'{case}_Q{q}']=n
            ax.plot(n.index,n,label=f'Q{q}')
        ax.set_title(names[case]);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'quintiles.png',dpi=150);plt.close(fig)
    pd.DataFrame(qnavs).to_json(OUT/'quintile_nav.json',orient='table',date_format='iso',double_precision=15)
    fac=pd.read_csv(DATA/'factors.csv',index_col=0,parse_dates=True).apply(pd.to_numeric,errors='coerce').resample('ME').last()
    mom=pd.read_csv(DATA/'factor_mom.csv',index_col=0,parse_dates=True).apply(pd.to_numeric,errors='coerce').resample('ME').last().iloc[:,0]
    rf=(1+fac.RF/100)**(1/12)-1
    F=pd.DataFrame({'MKT':fac.KOSPI.pct_change(fill_method=None)-rf,'SMB':fac.SMB.pct_change(fill_method=None),
                    'HML':fac.HML.pct_change(fill_method=None),'MOM':mom.pct_change(fill_method=None),'RF':rf})
    regressions=[]
    for case,f in frames.items():
        z=pd.concat([f.net.rename('r'),F],axis=1).dropna()
        fit=sm.OLS(z.r-z.RF,sm.add_constant(z[['MKT','SMB','HML','MOM']])).fit(cov_type='HAC',cov_kwds={'maxlags':12})
        regressions.append(dict(strategy=case,months=len(z),alpha_annual_pct=fit.params['const']*1200,
                               alpha_t=fit.tvalues['const'],market_beta=fit.params['MKT'],r_squared=fit.rsquared))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    sub=pd.DataFrame(subs);sub.pivot(index='strategy',columns='period',values='sharpe').plot.bar(ax=axes[0],title='Subperiod Sharpe')
    ss=pd.DataFrame([r for r in sensitivity if 'holding_limit' in r]);ss.pivot(index='strategy',columns='holding_limit',values='sharpe').plot.bar(ax=axes[1],title='Holding-count sensitivity')
    fig.tight_layout();fig.savefig(OUT/'robustness.png',dpi=150);plt.close(fig)
    dump('holdings.json',holdings);dump('universe_counts.json',counts);dump('unfilled_orders.json',unfilled)
    dump('sensitivity.json',sensitivity);dump('subperiods.json',subs);dump('annual_returns.json',annual)
    dump('quintile_metrics.json',qrows);dump('factor_regression.json',regressions)
    valuation_quality=[dict(strategy=k,missing_price_exposure_mean_pct=float(f.missing_return_exposure.mean()*100),
        missing_price_exposure_max_pct=float(f.missing_return_exposure.max()*100),
        affected_months=int(f.missing_return_exposure.gt(1e-8).sum())) for k,f in frames.items()]
    dump('valuation_quality.json',valuation_quality)
    result={'metrics':metrics,'benchmark':bm_metrics,'valuation_quality':valuation_quality,'settings':{
        'formation_start':str(dates[0].date()),'return_start':str(dates[1].date()),'return_end':str(dates[-1].date()),
        'initial_equity_won':CAPITAL,'target_long':1,'target_short':-1,'size_universe':'original quarterly top30% intersect annual publication age12m',
        'holding_counts':'independent maximum30 each side; if either side empty both cash; no skipped months',
        'arithmetic_validation':'positive R&D/revenue/ratio and relative consistency<=25%; >100% sales or amount repeated in a >100% ratio field quarantined for review',
        'three_year_rule':'consecutive FY y,y-1,y-2, all known and accepted at formation, no imputation',
        'weighted_newest_first':WEIGHTS.tolist(),'main_execution':'one-session order cap10% ADV20, fractional shares, no actual orders',
        'primary_returns':'original monthly1% cross-sectional winsorization; raw-return sensitivity exported',
        'trade_cost_each_traded_won':.0025,'short_borrow_annual':.03,'sharpe_rf':0,'annualization':12,'seed':SEED},
        'limitations':['Unpriced held positions are marked at zero return; exposure is disclosed in valuation_quality. Performance is provisional.',
            'Arithmetic quality screening is not complete raw-report/unit/accounting-scope verification.',
            'Source annual records do not encode consolidated/standalone or grant treatment; 3-year scope consistency not fully certifiable.',
            'Contemporaneous revision history and legacy sales revisions are incomplete; no current corrections retroactively inserted.',
            'Missing annual R&D is not zero; coverage and survivorship/name-mapping biases remain.',
            'Benchmark is price index; stock adjusted-price conventions can differ.',
            'Short availability, bans, collateral, recalls and dividend cash ledger unmodeled.',
            'Monthly reference execution and MDD; no intramonth stops or new OOS evaluation.',
            'Capacity-constrained exits can retain a position after its target becomes ineligible; target publication rule is asserted.'],
        'orders_submitted':0,'data_status':'ARITHMETICALLY_SCREENED_RESEARCH_WITH_UNRESOLVED_PRICE_GAPS'}
    dump('summary.json',result)
    sources=[DATA/'rnd_merged.parquet',DATA/'매출액.csv',DATA/'시가총액.csv',DATA/'20일평균거래대금.csv',
             DATA/'수정주가_일별_2013이후.csv',benchmark_path]
    dump('input_hashes.json',{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    korean={'latest_full':'최신1년값·가용기업전체','latest_common3':'최신1년값·3년공통표본',
            'mean3_common':'3년단순평균·3년공통표본','weighted3_common':'3년가중평균·3년공통표본'}
    view=pd.DataFrame(metrics);view['strategy']=view.strategy.map(korean)
    view=view[['strategy','cagr_pct','vol_pct','sharpe','mdd_pct','cash_target_months','mean_long_target_names','mean_short_target_names']].rename(columns={
        'strategy':'조건','cagr_pct':'연복리(%)','vol_pct':'연변동성(%)','sharpe':'샤프','mdd_pct':'월말MDD(%)',
        'cash_target_months':'현금대기월','mean_long_target_names':'평균롱종목수','mean_short_target_names':'평균숏종목수'})
    qc=json.loads((OUT/'record_quality_summary.json').read_text())
    report='<!doctype html><html lang="ko"><meta charset="utf-8"><title>오류 의심값 제외 후 3년 R&D 비교</title><style>body{font-family:Arial;max-width:1400px;margin:32px auto;line-height:1.65}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}.note{padding:16px;background:#fff1d7}</style><h1>R&D 검증 필터 적용 후 최신연도·3년평균 비교</h1>'
    report+='<p class="note"><strong>주가 평가 공백이 남아 있는 잠정 결과입니다.</strong> 미체결 포지션 중 수익률 미확인 부분은0%로 표시했습니다. 노출은 valuation_quality.json에 기록했으며 작지 않아 평균 방식의 우열을 확정할 수 없습니다. 기업행사·상장폐지 자료를 추가 대조해야 합니다.</p>'
    report+='<p>2015년2월~2026년2월 연속133개월. 시총상위30%·최근1년 공시 조건 유지, 군집 R&D 평균 게이트와 R&D/시가총액 순위 모두 각 입력으로 재계산했습니다. 3년공통표본의 세 방식은 같은 기업 집합·주가 군집을 사용합니다.</p>'
    report+=f'<p>원자료 {qc["total"]:,}건 중 산술검증 통과 {qc["accepted"]:,}건, 제외·검토격리 {qc["quarantined"]:,}건. R&D·매출·기재비율이 모두 양수이고 계산비율과 기재비율의 상대 차이가25% 이하여야 통과합니다. R&D/매출이100%를 넘거나, 100%보다 큰 비율 칸에 단위만 다른 R&D 금액이 동일하게 반복되는 값은 검토 대기로 격리했습니다. 실제 고집약 기업도 포함될 수 있어 전부 오류로 단정하지 않았고, 금액을 임의로 나눠 교정하지 않았습니다.</p>'
    report+='<p class="note">전체 원문·회계범위 검증을 완료한 데이터가 아닙니다. 특히 연결/별도·보조금 차감 정의와 과거 정정 이력은 원자료만으로 완전히 확인할 수 없습니다. 이 결과는 산술 검증 필터를 적용한 연구용 비교입니다.</p>'
    report+='<p>3년값은 연속된3개 사업연도만 사용하며 당시 이용가능했던 공시만 연결했습니다. 결측·오류 연도를0으로 채우거나 오래된 연도로 대체하지 않았습니다. 가중평균은 최신부터50%·30%·20%입니다. 롱·숏은 각각 최대30개를 독립적으로 고르고, 부족한 쪽은 그 수 그대로 동일가중합니다.</p>'
    report+='<p>초기 순자산1억원, 목표 롱1억원·숏1억원(총노출200%,순노출0). 실제 주문 변화에 ADV20의10% 한도를 적용하며 미체결은 기존 보유를 남깁니다. 편도비용25bp(수수료·세금·슬리피지 합산 가정), 대차연3%, 정수주 미반영. 월수익률은 원본처럼1% 윈저라이즈하며 원수익률 및 무제한체결 비교를 별도 제공합니다. 샤프 무위험0, 연환산12, 월말MDD입니다.</p>'
    report+=view.to_html(index=False,float_format=lambda x:f'{x:,.3f}')+'<img src="nav_comparison.png">'
    uncap=pd.DataFrame([x for x in sensitivity if x.get('ADV_capacity') is False]);uncap['strategy']=uncap.strategy.map(korean)
    report+='<h2>원본 무제한 체결 가정의 통제 비교</h2>'+uncap[['strategy','cagr_pct','vol_pct','sharpe','mdd_pct']].to_html(index=False,float_format=lambda x:f'{x:,.3f}')
    for title,values in [('기간별 성과',subs),('5분위 검증',qrows),('Carhart4요인 회귀 HAC12',regressions)]:
        report+=f'<h2>{title}</h2>'+pd.DataFrame(values).to_html(index=False,float_format=lambda x:f'{x:,.3f}')
    report+='<img src="quintiles.png"><img src="robustness.png"></html>'; (OUT/'report.html').write_text(report)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str),flush=True)

if __name__=='__main__':run()
