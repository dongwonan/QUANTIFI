"""실적(cand 77842) + 방산(U30) 한 계좌 시뮬레이션. 두 전략의 동결 규칙을 그대로 쓰고 현금만 공유."""
import numpy as np, pandas as pd, core, os, pickle
H=os.path.dirname(os.path.abspath(__file__))
CFG={'IS':dict(inp='../earnings_IS/is_input',s='2010-01-04',e='2022-12-29',drill='../drill_IS/results_is/U30'),
     'OOS':dict(inp='../earnings_OOS/oos_input',s='2023-01-01',e='2026-11-20',drill='../drill_OOS/results_oos/U30')}
def load(per):
    c=CFG[per]; f=f'{H}/cache_{per}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    run=core.run_candidate(c['inp'],77842,c['s'],c['e'])
    A=run['A']; tr=run['tr']; use=run['use']
    dix={d:i for i,d in enumerate(A['dates'])}; cix={c_:i for i,c_ in enumerate(A['codes'])}
    o=pd.read_csv(f"{c['drill']}/orders_50bp.csv",dtype={'code':str})
    ev=[]
    for e_,g in o.groupby('event',sort=False):
        b=g[g.side=='BUY']; s=g[g.side=='SELL']
        en=dix[pd.Timestamp(b.exec_date.iloc[0])]
        legs=[(cix[r.code],float(r.weight),dix[pd.Timestamp(s[s.code==r.code].exec_date.iloc[0])]) for r in b.itertuples()]
        ev.append(dict(event=e_,en=en,legs=legs))
    out=dict(P=A['P'],Pff=A['Pff'],dates=A['dates'],start=run['start'],end=run['end'],
             en=tr.en.to_numpy(),ex=tr.ex.to_numpy(),sidx=tr.sidx.to_numpy(),use=np.asarray(use),drill=ev,
             earn_ret={k:v[0] for k,v in run['sims'].items()},K=A['K'],CD=A['CD'])
    pickle.dump(out,open(f,'wb')); return out
def simulate(X,D,cost,w_e=0.10,earn=True):
    P,Pff,s,e=X['P'],X['Pff'],X['start'],X['end']
    en,ex,sidx,use=X['en'],X['ex'],X['sidx'],X['use']
    dev={d['en']:d for d in X['drill']}
    n=e-s+1; ret=np.zeros(n); expo_e=np.zeros(n); expo_d=np.zeros(n); scl=[]
    cash=1.0; navp=1.0; pos=[]   # [type, sidx, qty, exit]
    order=np.argsort(en,kind='stable'); j=0
    while j<len(order) and en[order[j]]<s: j+=1
    dlog=[]
    for t in range(s,e+1):
        cashp=cash; used=0.0
        if D>0 and t in dev:
            d=dev[t]; o=min(D*navp,cashp); sc=o/(D*navp) if D*navp>0 else 0
            for si,wt,xt in d['legs']:
                oo=o*wt; notional=oo/(1+cost); pos.append(['d',si,notional/P[t,si],xt]); cash-=oo
            used=o; dlog.append((d['event'],sc))
        idx=[]
        while j<len(order) and en[order[j]]==t:
            k=order[j]; j+=1
            if use[k] and earn: idx.append(k)
        if idx:
            tot=len(idx)*w_e*navp; av=cashp-used
            sc=1.0 if av>=tot else (av/tot if av>0 else 0.0)
            if sc>0:
                for k in idx:
                    o=w_e*navp*sc; notional=o/(1+cost); pos.append(['e',sidx[k],notional/P[t,sidx[k]],ex[k]]); cash-=o
            scl.append(sc)
        keep=[]; ve=vd=0.0
        for p in pos:
            if p[3]==t:
                g=p[2]*P[t,p[1]]; cash+=g*(1-cost)
            else:
                keep.append(p); v=p[2]*Pff[t,p[1]]
                if p[0]=='e': ve+=v
                else: vd+=v
        pos=keep; nav=cash+ve+vd; i=t-s
        ret[i]=nav/navp-1; expo_e[i]=ve/nav; expo_d[i]=vd/nav; navp=nav
    idx=X['dates'][s:e+1]
    return pd.DataFrame({'ret':ret,'expo_earn':expo_e,'expo_drill':expo_d},index=idx),dlog,np.array(scl)
def metrics(r,cd=None):
    nav=(1+r).cumprod(); n=len(r); o=dict(CAGR=nav.iloc[-1]**(252/n)-1,Vol=r.std()*np.sqrt(252),Sharpe_rf0=r.mean()/r.std()*np.sqrt(252),MDD=(nav/nav.cummax()-1).min(),cum=nav.iloc[-1]-1)
    if cd is not None:
        x=r-pd.Series(cd,index=r.index).shift(1).bfill()/100/252; o['Sharpe_CD91']=x.mean()/x.std()*np.sqrt(252)
    return o
