"""Controlled original-engine comparison; change only annual-publication age.

Frozen local package inputs (last complete market-cap month Feb2026), original
ADV20 proxy loader, lower10% liquidity cut, quarterly size universe, winsorized
monthly returns, original turnover/borrow accounting. The age condition is added
before graph construction. No execution/API/order code. This is model diagnosis,
not a broker-executable backtest; ADV participation, borrow availability, delisting
losses and historical R&D parsing limitations follow the legacy reproduction.
"""
from pathlib import Path
import importlib.util
import json
import os
import unicodedata
os.environ.setdefault('MPLCONFIGDIR',os.path.join(os.path.expanduser('~'), '.cache', 'mpl'))
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(os.environ.get('QUANTIFI_ROOT', '../data/team_project')).resolve()
PKG=ROOT/'rdme_pkg';OUT=ROOT/'backtests/repro_20261201/out/rdme_original_age_control_20261201'

def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n')

def publication_panel(me_index):
    D=PKG/'data';rn=pd.read_parquet(D/'rnd_merged.parquet')
    fs=pd.read_csv(D/'매출액.csv',dtype=str,low_memory=False);fs['code6']=fs['코드'].str[1:]
    sales=fs.set_index('code6').iloc[:,6:-1];sales=sales.loc[~sales.index.duplicated()].T
    sales.index=pd.to_datetime(sales.index,errors='coerce');sales=sales[sales.index.notna()]
    sales=sales.apply(lambda c:pd.to_numeric(c.astype(str).str.replace(',',''),errors='coerce'))*1000
    sy=sales.resample('YE').last();sy.index=sy.index.year
    rn['sales']=[sy.at[f,t] if f in sy.index and t in sy else np.nan for t,f in zip(rn.ticker,rn.fy)]
    dev=(rn.rnd_won/rn.sales*100/rn.ratio-1).abs();rn=rn[(dev<=.25)|dev.isna()]
    rn=rn[rn.rnd_won.notna()&rn.rcept_dt.notna()].drop_duplicates(['ticker','fy']).copy()
    codes=pd.read_csv(D/'universe_codes.csv',dtype=str);mapping=dict(zip(codes.code6,codes.name))
    rn['nm']=rn.ticker.map(mapping).fillna(rn.name.str.replace(r'^\(주\)|\(주\)$','',regex=True))
    rn['rcept_dt']=pd.to_datetime(rn.rcept_dt);rn['avail']=rn.rcept_dt+pd.offsets.MonthEnd(1)
    rn=rn.sort_values(['nm','avail','fy'])
    p=rn.pivot_table(index='avail',columns='nm',values='rcept_dt',aggfunc='last').resample('ME').last()
    grid=pd.date_range(min(p.index.min(),me_index.min()),me_index.max(),freq='ME')
    return p.reindex(grid).ffill().reindex(me_index)

def metrics(r):
    nav=pd.concat([pd.Series([1.],index=[r.index[0]-pd.offsets.MonthEnd(1)]),(1+r).cumprod()])
    return dict(months=len(r),start=r.index.min(),end=r.index.max(),cagr_pct=((1+r).prod()**(12/len(r))-1)*100,
        vol_pct=r.std()*np.sqrt(12)*100,sharpe=r.mean()/r.std()*np.sqrt(12),mdd_pct=(nav/nav.cummax()-1).min()*100)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Result retained')
    path=next(f for f in PKG.glob('rd_me_MST_*.py') if '중위값' in unicodedata.normalize('NFC',f.name))
    spec=importlib.util.spec_from_file_location('original_adapter',path);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    a.s.load_data=a.load_data_local;a.s.load_rnd=a.load_rnd_local
    print('Loading frozen original-engine inputs',flush=True);base=a.s.build_panels();pub=publication_panel(base['me'].index).reindex(columns=base['cols'])
    fresh=pd.DataFrame({t:pub.loc[t].gt(t-pd.DateOffset(months=12))&pub.loc[t].le(t) for t in pub.index}).T
    rows=[];navs={};audit=[];reproduction_error=None
    for fraction,tag in [(.3,'top30'),(1.,'all')]:
        a.s.MCAP_TOP=fraction;original_held=a.s.make_held_map(base)
        for use_age in [False,True]:
            key=f'{tag}_'+('recent12' if use_age else 'unlimited');P=base.copy()
            held=original_held
            if use_age:
                P['rnd']=base['rnd'].where(fresh);P['rd_me']=base['rd_me'].where(fresh)
                held={t:v&fresh.loc[t].reindex(v.index).fillna(False) for t,v in original_held.items()}
            print('Building',key,flush=True);labels=a.s.build_clusters(P,held)
            if use_age:
                for t,lab in labels.items():assert fresh.loc[t,lab.index].all()
            bt=a.backtest(P,labels,held,gate='mean')
            if key=='top30_unlimited':
                old=pd.read_csv(PKG/'rd_me_MST_mean_백테스트_월별.csv',index_col=0,parse_dates=True)
                assert bt.index.equals(old.index)
                reproduction_error=float((bt.net-old.net).abs().max());assert reproduction_error<1e-10
            for t,row in bt.iterrows():
                formed=pd.Timestamp(row['형성월']);ns=str(row['롱']).split(', ')+str(row['숏']).split(', ')
                if use_age:assert fresh.loc[formed,ns].all()
                audit.append(dict(strategy=key,date=t,formation=formed,universe=int(row['유니버스']),clusters=int(row['군집수'])))
            rows.append(dict(strategy=key,**metrics(bt.net)));navs[key]=(1+bt.net).cumprod()
            bt.to_json(OUT/f'{key}.json',orient='table',date_format='iso',double_precision=15)
    result=dict(metrics=rows,max_original_monthly_return_reproduction_error=reproduction_error,
        changed_only='R&D publication age, before clustering, within each universe pair',
        shared_original_conditions=['same package data','same percentile universe and quarterly refresh','same lower10% liquidity screen',
            'same weekly clusters and seed0','same monthly1% winsorized returns','same original turnover50bp and borrow3% cost formulas'],
        caveats=['Not GitHub full139-month reproduction: local cap history ends Feb2026,133months.',
            'top30_recent12 skips9 formation months for insufficient candidates; its124-return metrics are not a continuous133-month comparison.',
            'Local loader uses ADV20 proxy rather than repository ADV60; same in both paired cases.',
            'Original simulated unlimited execution/borrowing; no ADV10% order cap in this diagnostic.',
            'Legacy numeric/unit errors and missing delisting returns remain; not source-cleaned investment performance.'],orders_submitted=0)
    dump('summary.json',result);dump('monthly_universe_audit.json',audit)
    n=pd.DataFrame(navs);n=pd.concat([pd.DataFrame(1.,index=[pd.Timestamp('2015-01-31')],columns=n.columns),n])
    n.to_json(OUT/'nav.json',orient='table',date_format='iso',double_precision=15)
    n.plot(figsize=(11,5),title='Controlled original-engine comparison: publication age only');plt.grid(alpha=.25);plt.ylabel('Net NAV, initial=1');plt.tight_layout();plt.savefig(OUT/'comparison.png',dpi=160);plt.close()
    labels={'top30_unlimited':'시총상위30%·제한없음','top30_recent12':'시총상위30%·최근1년','all_unlimited':'전체·제한없음','all_recent12':'전체·최근1년'}
    v=pd.DataFrame([r for r in rows if r['months']==133]);v['strategy']=v.strategy.map(labels)
    v=v.rename(columns={'strategy':'조건','months':'개월','cagr_pct':'연복리(%)','vol_pct':'연변동성(%)','sharpe':'샤프','mdd_pct':'월말MDD(%)'})
    report='<!doctype html><html lang="ko"><meta charset="utf-8"><title>원본 조건 고정 공시일 비교</title><style>body{font-family:Arial;max-width:1200px;margin:30px auto;line-height:1.65}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}</style><h1>원본 계산 방식 고정: 최근1년 공시 조건 비교</h1><p>2015년2월~2026년2월,133개월. 로컬에 저장된 원본 평균 게이트 결과를 월별 수익률 기준으로 재현한 뒤 공시일 제한만 추가했습니다. 앞선 확장 백테스트와 구분되는 통제 비교입니다.</p>'
    report+=v.to_html(index=False,float_format=lambda x:f'{x:,.3f}')+f'<p>저장된 원본 월별 수익률과 최대 차이: {reproduction_error:.2e}.</p>'
    report+='<p>월별1% 윈저라이즈·하위10% 유동성 제외·분기 시총 유니버스·원래 비용 계산을 고정했습니다. 로컬 데이터는 ADV20 대용 자료를 사용하므로 깃허브의 ADV60·139개월 결과와 완전히 동일하지는 않습니다.</p><p>시총상위30%+최근1년 조합은 후보 부족으로9개월이 생략되어124개 관측치만 있습니다. 연속133개월과 직접 비교하지 않도록 위 표에서 제외했습니다.</p><p>공매도·무제한 체결·상장폐지 결측·R&D 단위 오류는 원본의 미검증 가정을 그대로 갖습니다. 실거래 가능한 검증 성과로 해석하면 안 됩니다.</p><img src="comparison.png"></html>'
    (OUT/'report.html').write_text(report);print(json.dumps(result,ensure_ascii=False,indent=2,default=str),flush=True)

if __name__=='__main__':run()
