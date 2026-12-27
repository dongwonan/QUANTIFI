#!/usr/bin/env python3
"""CES 동조성 롱숏 전략 엔진 (spec/04_CES.md v4.1, 00_공통규칙.md v3 + 수정 20261126).
IS 후보 계산과 OOS 실행이 같은 코드를 씁니다. OOS 실행:
  python run_oos.py --input oos_input --out results_oos            (기본 기간 2023-01-01~2026-11-20)
  python run_oos.py --input is_input --out tmp --start 2010-01-01 --end 2022-12-31   (IS 재현 확인)
동결 파라미터는 --params(기본: 이 파일 옆 selected_params.json)에서 읽고, 후보 순회는 하지 않습니다.
"""
import argparse, json, os, hashlib, math
import numpy as np, pandas as pd

COSTS = {'50bp': 0.0025, '80bp': 0.0040}    # 편도
BORROW = 0.03                                 # 연, 달력일/365
MIN_OBS_FRAC = 0.8
CAP = 0.35                                    # 민감도용

# ---------------------------------------------------------------- 입력
def load_inputs(inp, cut=None):
    d = os.path.join(inp, 'data')
    rp = lambda f: pd.read_parquet(os.path.join(d, f))
    D = {}
    sp, tr, tv = rp('signal_price.parquet'), rp('total_return_price.parquet'), rp('trading_value.parquet')
    D['mc'] = rp('market_cap_snapshots.parquet')
    D['wics'] = rp('wics_classification.parquet')
    D['caq'] = rp('corporate_action_quotes.parquet')
    D['events'] = pd.read_csv(os.path.join(d, 'events.csv'), parse_dates=['signal_date', 'entry_date', 'regular_exit_date', 'published_date'])
    D['anchors'] = pd.read_csv(os.path.join(d, 'anchors.csv'), parse_dates=['entry', 'exit', 'signal', 'sector_source', 'published'])
    D['mergers'] = pd.read_csv(os.path.join(d, 'mergers.csv'), parse_dates=['effective_date', 'exit_date'])
    D['settle'] = pd.read_csv(os.path.join(d, 'settlement_assumptions.csv'), parse_dates=['date'])
    cal = pd.read_csv(os.path.join(inp, 'calendar.csv'), parse_dates=['date'])
    D['cal'] = pd.DatetimeIndex(cal.loc[cal.trading_day == 1, 'date']).sort_values()
    D['cutoff'] = pd.read_csv(os.path.join(inp, 'top30_cutoff.csv'), parse_dates=['date']).set_index('date')
    D['k200'] = pd.read_csv(os.path.join(inp, 'kospi200.csv'), parse_dates=['date']).set_index('date')['kospi200_close']
    D['cd91'] = pd.read_csv(os.path.join(inp, 'cd91.csv'), parse_dates=['date']).set_index('date')['cd91_annual_pct']
    cn = pd.read_csv(os.path.join(inp, 'code_name_current.csv'), dtype=str)
    D['code'] = dict(zip(cn.name, cn.code))
    if cut is not None:                       # 절단 재실행(감사)용
        cut = pd.Timestamp(cut)
        sp, tr, tv = sp.loc[:cut], tr.loc[:cut], tv.loc[:cut]
        for k in ['mc', 'wics', 'caq']: D[k] = D[k].loc[:cut]
        D['cal'] = D['cal'][D['cal'] <= cut]
        D['cutoff'] = D['cutoff'].loc[:cut]; D['k200'] = D['k200'].loc[:cut]; D['cd91'] = D['cd91'].loc[:cut]
        D['events'] = D['events'][D['events'].signal_date <= cut]
        D['anchors'] = D['anchors'][D['anchors'].signal <= cut]
    # 가격 유효성: 최초 양의 거래대금 이후, 양수 가격만 (결측은 채우지 않음)
    valid = tv.reindex(index=sp.index, columns=sp.columns).gt(0).cummax()
    D['sp'] = sp.where(valid & (sp > 0)).astype(float)
    D['tr'] = tr.where(valid & (tr > 0)).astype(float)
    D['last'] = D['tr'].index.max() if len(D['tr']) else D['cal'].max()   # 가격 자료가 없으면(2013년 이전 절단) 달력 말일
    return D

# ---------------------------------------------------------------- 신호
def event_universe(D, yr):
    e = D['events'].set_index('ces_year').loc[yr]
    a = D['anchors'][D['anchors'].year == yr]
    sig = e.signal_date
    cutv = float(D['cutoff'].loc[sig, 'cutoff_mcap_mil']) * 1e6   # 백만원 -> 원, 문자 그대로 >= 비교
    mcap = D['mc'].loc[sig]
    spx = D['sp'].loc[sig]
    anchors_all = set(a.stock)
    U = {}
    for sec, g in a.groupby('sector', sort=False):
        ss = g.sector_source.iloc[0]
        assert (g.sector_source == ss).all()
        snap = D['wics'].loc[ss]
        members = [s for s in snap.index[snap == sec]]
        cands = [s for s in members if s not in anchors_all and pd.notna(mcap.get(s)) and mcap[s] >= cutv and pd.notna(spx.get(s))]
        U[sec] = dict(anchors=list(g.stock), cands=cands, sector_source=ss,
                      published=g.published.max(), source_ids=';'.join(sorted(set(g.source_ids))))
    return e, U

def compute_scores(D, e, U, method, L):
    sp = D['sp']; i = sp.index.get_loc(e.signal_date)
    W = sp.iloc[max(0, i - L): i + 1]
    R = (W / W.shift(1) - 1).iloc[1:]            # 신호일까지 최대 L개 일수익 (결측은 결측)
    need = MIN_OBS_FRAC * L
    out = {}
    for sec, u in U.items():
        sc = {}; dropped = []
        for s in u['cands']:
            cs = []; ok = True
            for an in u['anchors']:
                m = R[s].notna() & R[an].notna()
                if m.sum() < need: ok = False; break
                x, y = R.loc[m, s], R.loc[m, an]
                if method == 'spearman': x, y = x.rank(), y.rank()
                if x.std() == 0 or y.std() == 0: ok = False; break
                cs.append(float(np.corrcoef(x.values, y.values)[0, 1]))
            if ok: sc[s] = float(np.mean(cs))
            else: dropped.append(s)
        out[sec] = dict(scores=sc, dropped=dropped)
    return out

def side_weights(names, mcap, W):
    if W == 'equal' or (W == 'mcap_cap35' and len(names) * CAP < 1):
        return {s: 1 / len(names) for s in names}
    m = np.array([mcap[s] for s in names], float); w = m / m.sum()
    if W == 'mcap_cap35':                      # 상한 35%, 초과분을 상한 미만 종목에 시총비례 재배분
        capped = np.zeros(len(w), bool)
        for _ in range(100):
            over = (w > CAP + 1e-12) & ~capped
            if not over.any(): break
            capped |= over; w[capped] = CAP
            rest = ~capped; w[rest] = m[rest] / m[rest].sum() * (1 - CAP * capped.sum())
    return dict(zip(names, w))

def build_positions(D, e, U, S, Q, W):
    mcap = D['mc'].loc[e.signal_date]
    secs = {}; log = []
    for sec, u in U.items():
        sc = S[sec]['scores']; n = len(sc)
        if n < 2:
            log.append(dict(sector=sec, n=n, traded=False, reason='n<2')); continue
        order = sorted(sc, key=lambda s: -sc[s])          # 동점은 WICS 열 순서(안정 정렬)
        k = max(1, n // Q)
        secs[sec] = dict(n=n, k=k, long=order[:k], short=order[-k:], n_anchor=len(u['anchors']))
        log.append(dict(sector=sec, n=n, traded=True, k=k))
    tot = sum(v['n_anchor'] for v in secs.values())
    pos = {}   # stock -> dict(w(signed), sector, score, legs)
    for sec, v in secs.items():
        b = v['n_anchor'] / tot; v['budget'] = b
        for side, sgn in (('long', 1), ('short', -1)):
            for s, w in side_weights(v[side], mcap, W).items():
                p = pos.setdefault(s, dict(w=0.0, sector=sec, score=S[sec]['scores'][s], mcap=float(mcap[s])))
                p['w'] += sgn * b * w                      # 같은 종목 롱·숏 상계
    return secs, pos, log

# ---------------------------------------------------------------- 매매 시뮬레이션
def simulate_event(D, e, U, pos, ES, XS, cost, nav0=1.0, ledger=False, period_end=None):
    """하나의 행사를 NAV0 기준으로 시뮬레이션. 반환: dict(dates, ret, gross, npos, active, summ, orders, notes)"""
    td = D['tr'].index
    if period_end is not None: td = td[td <= period_end]
    T = len(td) - 1
    yr = int(e.name)
    e0 = td.get_loc(e.entry_date) if e.entry_date in td else None
    if e0 is None or e0 + ES > T:
        return None                                       # 체결일이 자료 밖: 실행하지 않음
    t0 = e0 + ES
    xr = td.searchsorted(e.regular_exit_date)
    tx = xr + XS; unclosed_all = tx > T
    if unclosed_all: tx = T
    assert tx > t0, (yr, ES, XS)
    names = [s for s, p in pos.items() if abs(p['w']) > 1e-15]
    P = D['tr'].reindex(columns=names)
    orders = []; notes = []
    held = []
    mer = D['mergers'][D['mergers'].ces_year == yr].set_index('stock') if len(D['mergers']) else None
    stl = D['settle'][D['settle'].ces_year == yr].set_index('stock') if len(D['settle']) else None
    for s in names:
        p0 = P.at[td[t0], s]
        if pd.isna(p0):
            notes.append(f'{yr} {s}: 체결일 가격 없음 -> 건너뜀(비중 현금 유지)'); continue
        q = pos[s]['w'] * nav0 / p0
        px = P[s].copy()
        # 청산일 결정
        ex = tx; unc = unclosed_all; exit_price = None; tag = ''
        if not unc:
            j = ex
            while j <= T and pd.isna(px.get(td[j], np.nan)): j += 1
            if j > T: ex, tag = tx, f'가격 단절(마지막 가격 {px.loc[:td[tx]].last_valid_index().date()}): 정규 청산일에 마지막 가격으로 청산'
            elif j != tx: ex, tag = j, f'청산일 가격 없음 -> {td[j].date()} 청산'
        if mer is not None and s in mer.index:
            r = mer.loc[s]; eff = td.searchsorted(r.effective_date)
            if eff <= ex:
                succ = D['tr'][r.successor] if r.successor in D['tr'] else D['caq'][r.successor]
                px.loc[td[eff]:] = r.share_ratio * succ.reindex(px.loc[td[eff]:].index)
                xj = td.searchsorted(r.exit_date)
                if xj > T: ex, unc = T, True
                else: ex, unc, exit_price = xj, False, r.share_ratio * r.exit_close
                tag = f'합병 승계({r.successor}, 비율 {r.share_ratio}, 효력 {td[eff].date()}, 청산 {r.exit_date.date()})'
        if stl is not None and s in stl.index:
            r = stl.loc[s]; sj = td.searchsorted(r.date)
            if t0 < sj <= T and (sj <= ex or unc):
                ex, unc, exit_price = sj, False, float(r.recorded_price)
                tag = f'정산 가정({r.reason}, {r.date.date()}, 거래 가능성 미검증)'
        held.append(dict(s=s, q=q, p0=p0, ex=ex, unc=unc, exit_price=exit_price, px=px, tag=tag))
        if tag: notes.append(f'{yr} {s}: {tag}')
    if not held: return None
    tend = max(h['ex'] for h in held)
    dates = td[t0:tend + 1]; n = len(dates)
    nav = np.empty(n); nav_prev = nav0
    gross = np.zeros(n); npos = np.zeros(n, int); active = np.zeros(n, bool); active[1:] = True
    PM = np.column_stack([h['px'].reindex(dates).ffill().values for h in held])   # 보유 중 결측은 직전가 평가
    for c, h in enumerate(held):
        if h['exit_price'] is not None: PM[h['ex'] - t0, c] = h['exit_price']
    q = np.array([h['q'] for h in held]); exr = np.array([h['ex'] - t0 for h in held])
    unc = np.array([h['unc'] for h in held]); short = q < 0
    entry_cost = cost * np.abs(q * PM[0]).sum()
    acc = dict(long=0.0, short=0.0, cost=entry_cost, borrow=0.0)
    nav[0] = nav0 - entry_cost
    cal_days = np.r_[0, np.diff(dates.values).astype('timedelta64[D]').astype(int)]
    for t in range(1, n):
        live = (t <= exr)
        dp = (PM[t] - PM[t - 1]) * q * live
        acc['long'] += dp[~short].sum(); acc['short'] += dp[short].sum()
        bor = BORROW * (np.abs(q) * PM[t - 1] * (short & live)).sum() * cal_days[t] / 365
        xc = cost * (np.abs(q) * PM[t] * ((exr == t) & ~unc)).sum()
        acc['borrow'] += bor; acc['cost'] += xc
        nav[t] = nav[t - 1] + dp.sum() - bor - xc
    for t in range(n):
        hold = (t < exr) | ((t == exr) & unc)
        gross[t] = (np.abs(q) * PM[t] * hold).sum() / nav[t]; npos[t] = hold.sum()
    ret = nav / np.r_[nav0, nav[:-1]] - 1
    summ = dict(ces_year=yr, entry_exec=dates[0].date(), exit_exec=dates[-1].date(), nav_start=nav0, nav_end=nav[-1],
                long_pnl=acc['long'] / nav0, short_pnl=acc['short'] / nav0, trade_cost=acc['cost'] / nav0,
                borrow_cost=acc['borrow'] / nav0, net_ret=nav[-1] / nav0 - 1,
                n_long=int((q > 0).sum()), n_short=int(short.sum()), unclosed=bool(unc.any()), n_days=n)
    if ledger:
        sig = e.signal_date
        for c, h in enumerate(held):
            p = pos[h['s']]; u = U[p['sector']]
            base = dict(ces_year=yr, code=D['code'].get(h['s'], ''), name=h['s'], sector=p['sector'],
                        direction='long' if h['q'] > 0 else 'short', weight=p['w'], score=p['score'], signal_mcap_won=p['mcap'],
                        decision_date=sig.date(),
                        info_source=f"anchors[{u['source_ids']}]; wics@{u['sector_source'].date()}; mcap/signal_price@{sig.date()}",
                        info_public_date=u['published'].date(), wics_snapshot_date=u['sector_source'].date(),
                        price_data_end=sig.date())
            orders.append(dict(base, action='entry', exec_date=dates[0].date(), price=h['p0'], qty=h['q'],
                               notional=abs(h['q'] * h['p0']), cost=cost * abs(h['q'] * h['p0']), unclosed=False, note=''))
            xi = exr[c]
            orders.append(dict(base, action='exit' if not h['unc'] else 'mark_unclosed', exec_date=dates[xi].date(),
                               price=PM[xi, c], qty=-h['q'], notional=abs(h['q'] * PM[xi, c]),
                               cost=0.0 if h['unc'] else cost * abs(h['q'] * PM[xi, c]), unclosed=bool(h['unc']), note=h['tag']))
    return dict(dates=dates, ret=ret, nav=nav, gross=gross, npos=npos, active=active, summ=summ, orders=orders, notes=notes)

# ---------------------------------------------------------------- 지표
def period_days(D, start, end):
    c = D['cal']; c = c[(c >= pd.Timestamp(start)) & (c <= pd.Timestamp(end)) & (c <= D['last'])]
    return c

def metrics(ret, days, cd91, n_events=None, win=None, avg_exp=None):
    r = pd.Series(ret, index=days)
    nav = (1 + r).cumprod()
    rf = cd91.reindex(cd91.index.union(days)).ffill().shift(1).reindex(days) / 100 / 252   # 전 거래일 CD91
    ex = r - rf
    sd = r.std(ddof=1)
    return dict(CAGR=nav.iloc[-1] ** (252 / len(r)) - 1, Vol=sd * math.sqrt(252),
                Sharpe_cd91=ex.mean() / ex.std(ddof=1) * math.sqrt(252) if ex.std() > 0 else np.nan,
                Sharpe_rf0=r.mean() / sd * math.sqrt(252) if sd > 0 else np.nan,
                MDD=(nav / nav.cummax() - 1).min(), n_events=n_events, win_rate=win, avg_gross_exposure=avg_exp,
                n_days=len(r), nav_end=nav.iloc[-1])

def k200_returns(D, days):
    k = D['k200']
    r = (k / k.shift(1) - 1).reindex(days).fillna(0.0)
    r.iloc[0] = 0.0                       # 첫날 종가 매수(전략과 같은 현금 시작)
    return r

# ---------------------------------------------------------------- 실행 (동결 파라미터 1개)
def run_strategy(D, params, start, end, ledger=True):
    days = period_days(D, start, end)
    ev = D['events'].set_index('ces_year')
    ev = ev[(ev.entry_date >= days[0]) & (ev.signal_date <= days[-1])]
    out = {}
    for ck, cost in COSTS.items():
        ret = pd.Series(0.0, index=days); gross = pd.Series(0.0, index=days); npos = pd.Series(0, index=days)
        active = pd.Series(False, index=days)
        nav = 1.0; summs = []; orders = []; notes = []; elog = []
        for yr, e in ev.iterrows():
            e = e.copy(); e.name = yr
            ee, U = event_universe(D, yr); ee.name = yr
            S = compute_scores(D, ee, U, params['METHOD'], int(params['LOOKBACK']))
            secs, pos, log = build_positions(D, ee, U, S, int(params['QUANT']), params['WEIGHT'])
            for l in log: elog.append(dict(ces_year=yr, **l, n_dropped_obs=len(S[l['sector']]['dropped'])))
            if not pos: notes.append(f'{yr}: 매매 중분류 없음'); continue
            sim = simulate_event(D, ee, U, pos, int(params['ENTRY_SHIFT']), int(params['EXIT_SHIFT']), cost, nav0=nav,
                                 ledger=ledger, period_end=days[-1])
            if sim is None: notes.append(f'{yr}: 체결일이 기간 밖 또는 체결 종목 없음'); continue
            assert (ret.loc[sim['dates']] == 0).all(), '행사 기간 겹침'
            ret.loc[sim['dates']] = sim['ret']; gross.loc[sim['dates']] = sim['gross']; npos.loc[sim['dates']] = sim['npos']
            active.loc[sim['dates']] = sim['active']
            nav = sim['nav'][-1]
            s = sim['summ']; s['sectors'] = '; '.join(f"{k}(n={v['n']},k={v['k']},예산={v['budget']:.3f})" for k, v in secs.items())
            summs.append(s); orders += sim['orders']; notes += sim['notes']
        out[ck] = dict(ret=ret, gross=gross, npos=npos, active=active, summ=pd.DataFrame(summs), orders=pd.DataFrame(orders),
                       notes=notes, elog=pd.DataFrame(elog))
    return days, out

def write_outputs(D, days, out, outdir, params):
    os.makedirs(outdir, exist_ok=True)
    a, b = out['50bp'], out['80bp']
    dr = pd.DataFrame({'date': days.date, 'ret_50bp': a['ret'].values, 'nav_50bp': (1 + a['ret']).cumprod().values,
                       'ret_80bp': b['ret'].values, 'nav_80bp': (1 + b['ret']).cumprod().values,
                       'gross_exposure': a['gross'].values, 'n_positions': a['npos'].values})
    dr.to_csv(os.path.join(outdir, 'daily_returns.csv'), index=False, float_format='%.12g')
    for ck in COSTS: out[ck]['orders'].to_csv(os.path.join(outdir, f'orders_{ck}.csv'), index=False, float_format='%.12g')
    k = k200_returns(D, days); kn = (1 + k).cumprod()
    ep = []
    for ck in COSTS:
        for _, s in out[ck]['summ'].iterrows():
            kr = kn.loc[pd.Timestamp(s.exit_exec)] / kn.loc[pd.Timestamp(s.entry_exec)] - 1
            ep.append(dict(cost=ck, **s.to_dict(), kospi200_ret=kr, excess_vs_kospi200=s.net_ret - kr))
    pd.DataFrame(ep).to_csv(os.path.join(outdir, 'event_pnl.csv'), index=False, float_format='%.10g')
    out['50bp']['elog'].to_csv(os.path.join(outdir, 'sector_log.csv'), index=False)
    rows = []
    for ck in COSTS:
        sm = out[ck]['summ']
        rows.append(dict(series=f'strategy_{ck}', **metrics(out[ck]['ret'].values, days, D['cd91'], len(sm),
                     float((sm.net_ret > 0).mean()) if len(sm) else np.nan, float(out[ck]['gross'].mean()))))
    rows.append(dict(series='KOSPI200_buy_hold', **metrics(k.values, days, D['cd91'], None, None, 1.0)))
    same = k.where(a['active'], 0.0)
    rows.append(dict(series='KOSPI200_same_days', **metrics(same.values, days, D['cd91'], None, None, float(a['active'].mean()))))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'metrics.csv'), index=False, float_format='%.10g')
    with open(os.path.join(outdir, 'run_notes.txt'), 'w') as f:
        f.write(json.dumps(params, ensure_ascii=False) + '\n')
        for ck in COSTS: f.write(f'[{ck}]\n' + '\n'.join(out[ck]['notes']) + '\n')
    h = {fn: hashlib.sha256(open(os.path.join(outdir, fn), 'rb').read()).hexdigest()
         for fn in sorted(os.listdir(outdir)) if fn.endswith('.csv')}
    json.dump(h, open(os.path.join(outdir, 'output_hashes.json'), 'w'), indent=1)
    return h

def verify_manifest(inp, manifest):
    if not manifest or not os.path.exists(manifest): return None
    m = json.load(open(manifest)); res = {}
    root = os.path.dirname(os.path.abspath(inp))
    for p, v in m.items():
        fp = os.path.join(root, p)
        res[p] = os.path.exists(fp) and hashlib.sha256(open(fp, 'rb').read()).hexdigest() == v['sha256']
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--params', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selected_params.json'))
    ap.add_argument('--start', default='2023-01-01'); ap.add_argument('--end', default='2026-11-20')
    ap.add_argument('--manifest', default=None, help='입력 MANIFEST.json (있으면 SHA256 대조 결과 기록)')
    ap.add_argument('--cut', default=None, help='감사용: 입력을 이 날짜에서 잘라 실행')
    a = ap.parse_args()
    P = json.load(open(a.params)); params = P.get('params', P)
    D = load_inputs(a.input, cut=a.cut)
    days, out = run_strategy(D, params, a.start, a.end if a.cut is None else min(a.end, a.cut))
    h = write_outputs(D, days, out, a.out, params)
    mv = verify_manifest(a.input, a.manifest)
    if mv is not None:
        json.dump(mv, open(os.path.join(a.out, 'manifest_check.json'), 'w'), ensure_ascii=False, indent=1)
        print('manifest all ok:', all(mv.values()))
    print(json.dumps(h, indent=1))
