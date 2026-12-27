#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MSCI Korea Standard 신규 편입 전략 — 엔진 겸 OOS 실행기.

IS 단계의 모든 계산(후보 비교, 민감도, 감사)도 이 파일의 함수를 그대로 씁니다.
OOS 평가 환경 사용법 (설정 변경 없이):
    python run_oos.py --input oos_input --out results_oos
IS 재현 확인:
    python run_oos.py --input is_input --out <dir> --period is
"""
import argparse, json, os, sys, hashlib
import numpy as np
import pandas as pd

PERIODS = {'is': ('2010-01-01', '2022-12-31'), 'oos': ('2023-01-01', '2026-11-20')}
FIRST_REVIEW = '2010-05'          # 편입 명단은 2010-05 리뷰부터
COSTS = {'50bp': 0.0025, '80bp': 0.0040}   # 편도
ENTRY_OFF = {'D0': 0, 'D0+2': 2, 'D0+4': 4}
EXIT_OFF = {'R-2': -2, 'R-1': -1, 'R': 0, 'R+1': 1}
CAP_VAL = {'100%': 1.0, '50%': 0.5, '35%': 0.35}
INFO_SOURCE = 'MSCI SAIR 정기리뷰 발표(msci_reviews_standard.csv, msci_additions.csv)'


# ---------------------------------------------------------------- 입력
def load_inputs(d):
    cal = pd.read_csv(os.path.join(d, 'calendar.csv'), parse_dates=['date'])
    td = pd.DatetimeIndex(cal.loc[cal.trading_day == 1, 'date']).sort_values()

    def pq(n):
        x = pd.read_parquet(os.path.join(d, n + '.parquet'))
        x.index = pd.to_datetime(x.index)
        return x.reindex(td).astype('float64')
    price, mcap = pq('price_tr'), pq('mcap')
    cut = (pd.read_csv(os.path.join(d, 'top30_cutoff.csv'), parse_dates=['date'])
           .set_index('date')['cutoff_mcap_mil'].reindex(td).astype('float64'))
    rv = pd.read_csv(os.path.join(d, 'msci_reviews_standard.csv'), dtype=str)
    add = pd.read_csv(os.path.join(d, 'msci_additions.csv'), dtype=str)
    k2 = (pd.read_csv(os.path.join(d, 'kospi200.csv'), parse_dates=['date'])
          .set_index('date')['kospi200_close'].reindex(td).astype('float64'))
    cd = pd.read_csv(os.path.join(d, 'cd91.csv'), parse_dates=['date']).set_index('date')['cd91_annual_pct']
    cd = cd.reindex(cd.index.union(td)).ffill().reindex(td).astype('float64')
    return dict(td=td, price=price, mcap=mcap, P=price.to_numpy(), M=mcap.to_numpy(),
                col={c: i for i, c in enumerate(price.columns)}, cut=cut.to_numpy(),
                rv=rv, add=add, k2=k2, cd=cd)


# ---------------------------------------------------------------- 비중
def weights(mc, cap, mode):
    """mc: 진입 전 거래일 시가총액 배열. mode: redistribute(주 방식) | cash | equal"""
    n = len(mc)
    if mode == 'equal':
        return np.full(n, 1.0 / n)
    w = mc / mc.sum()
    if cap >= 1.0:
        return w
    if mode == 'cash':                       # 민감도: min(시총비중, CAP), 재배분 없음
        return np.minimum(w, cap)
    if n * cap < 1.0:                        # 종목 수 × CAP < 1 → 동일가중
        return np.full(n, 1.0 / n)
    fixed = np.zeros(n, bool)
    while True:
        free = ~fixed
        rem = 1.0 - cap * fixed.sum()
        wf = np.where(free, mc / mc[free].sum() * rem, cap)
        over = free & (wf > cap + 1e-12)
        if not over.any():
            return wf
        fixed |= over


# ---------------------------------------------------------------- 일정
def schedule(D, p, start, end, exclude=()):
    """리뷰별 매매 계획. p = dict(ENTRY, EXIT, CAP, cap_mode)"""
    td, P, M, col, cut = D['td'], D['P'], D['M'], D['col'], D['cut']
    n = len(td)
    s_idx = int(td.searchsorted(pd.Timestamp(start), 'left'))
    e_idx = int(td.searchsorted(pd.Timestamp(end), 'right')) - 1
    cap = CAP_VAL[p['CAP']] if isinstance(p['CAP'], str) else float(p['CAP'])
    plans, log = [], []
    last_exit = -1
    rv = D['rv'].sort_values('announcement_kst')
    for r in rv.itertuples():
        if r.review < FIRST_REVIEW:
            continue
        ann = pd.Timestamp(r.announcement_kst)
        # D0 = announcement_kst 다음 거래일 (공통규칙 3절: 시각 없는 날짜 정보는 다음 거래일부터)
        i0 = int(td.searchsorted(ann, 'right'))
        reb = pd.Timestamp(r.rebalance_date)
        iR = int(td.searchsorted(reb, 'right')) - 1 if reb <= td[-1] else None  # 휴장이면 직전 거래일
        ie = i0 + ENTRY_OFF[p['ENTRY']]
        ix = (iR + EXIT_OFF[p['EXIT']]) if iR is not None else None
        rec = dict(review=r.review, announcement_kst=r.announcement_kst, rebalance_date=r.rebalance_date,
                   D0=td[i0].date().isoformat() if i0 < n else '', R=td[iR].date().isoformat() if iR is not None else '',
                   entry_date='', exit_date='', status='', n_listed=0, n_positions=0,
                   excluded_top30='', excluded_other='', weights='')
        adds = D['add'][D['add'].review == r.review]
        rec['n_listed'] = len(adds)
        if len(adds) == 0:
            continue                         # 신규 편입 없는 리뷰는 표에서 생략
        if ie >= n or ie < s_idx or ie > e_idx:
            continue                         # 이 기간의 진입이 아님
        rec['entry_date'] = td[ie].date().isoformat()
        if ix is not None and ix < n:
            rec['exit_date'] = td[ix].date().isoformat()
        if r.review in exclude:
            rec['status'] = 'excluded_loo'; log.append(rec); continue
        if ix is not None and ie >= ix:
            rec['status'] = 'no_trade_entry>=exit'; log.append(rec); continue
        if ie <= last_exit:
            rec['status'] = 'skipped_overlap_with_prior_review'; log.append(rec); continue
        sig = ie - 1
        codes, names, mcs, ex_top, ex_oth = [], [], [], [], []
        for a in adds.itertuples():
            if a.code not in col:
                ex_oth.append(f'{a.code}:가격자료없음'); continue
            j = col[a.code]
            pm, mm = P[sig, j], M[sig, j]
            if np.isnan(pm) or np.isnan(mm) or mm <= 0:
                ex_oth.append(f'{a.code}:진입전일 가격/시총없음'); continue
            if np.isnan(cut[sig]) or mm < cut[sig]:
                ex_top.append(f'{a.code}({a.name}) mcap={mm:.0f} < cut={cut[sig]:.0f}'); continue
            if np.isnan(P[ie, j]):
                ex_oth.append(f'{a.code}:진입일 가격없음'); continue
            codes.append(a.code); names.append(a.name); mcs.append(mm)
        rec['excluded_top30'] = '; '.join(ex_top)
        rec['excluded_other'] = '; '.join(ex_oth)
        if not codes:
            rec['status'] = 'no_trade_empty_universe'; log.append(rec); continue
        w = weights(np.array(mcs), cap, p.get('cap_mode', 'redistribute'))
        rec['n_positions'] = len(codes)
        rec['weights'] = '; '.join(f'{c}({nm}):{x:.4f}' for c, nm, x in zip(codes, names, w))
        # 종목별 실제 청산일: 계획 청산일 이후 가격이 있는 첫날 (공통규칙 4절)
        exits = []
        for c in codes:
            j = col[c]
            k = ix
            if k is not None:
                while k < n and np.isnan(P[k, j]):
                    k += 1
            exits.append(k if (k is not None and k < n) else None)
        final_exit = max((k if k is not None else 10**9) for k in exits)
        last_exit = final_exit
        rec['status'] = 'traded'
        log.append(rec)
        plans.append(dict(review=r.review, ann=r.announcement_kst, sig=sig, ie=ie, ix=ix,
                          codes=codes, names=names, mcap=mcs, w=w, exits=exits, rec=rec))
    return plans, log, s_idx, e_idx


# ---------------------------------------------------------------- 시뮬레이션
def simulate(D, p, start, end, costs=('50bp', '80bp'), exclude=(), ledger=True):
    td, P = D['td'], D['P']
    plans, log, s_idx, e_idx = schedule(D, p, start, end, exclude)
    days = td[s_idx:e_idx + 1]
    T = len(days)
    out = {'dates': days, 'plans': plans, 'log': log}
    for ck in costs:
        c = COSTS[ck]
        nav = np.empty(T); expo = np.zeros(T); npos = np.zeros(T, int)
        cash = 1.0
        pos = {}                 # j -> [shares, exit_idx, plan, code, name]
        buys = {}
        for pl in plans:
            buys.setdefault(pl['ie'], []).append(pl)
        orders = []
        nav_prev = 1.0
        last_px = {}
        for t in range(s_idx, e_idx + 1):
            # 1) 청산 (매도)
            for j in list(pos):
                sh, xk, pl, code, name = pos[j]
                if xk is not None and xk == t:
                    px = P[t, j]
                    proceeds = sh * px * (1 - c)
                    cash += proceeds
                    if ledger:
                        orders.append(dict(event=pl['review'], code=code, name=name, side='SELL',
                                           decision_date=td[t].date().isoformat(), exec_date=td[t].date().isoformat(),
                                           price=px, qty=sh, notional=sh * px, cost=sh * px * c,
                                           info_source=INFO_SOURCE, info_public_date=pl['ann'],
                                           mcap_date='', planned_exit=td[pl['ix']].date().isoformat(),
                                           delayed_exit=int(t != pl['ix'])))
                    del pos[j]
            # 2) 진입 (매수): 직전 거래일 종가 기준 NAV의 100% (같은 날 매도대금 미사용: 겹침은 schedule에서 차단)
            for pl in buys.get(t, []):
                budget = nav_prev
                for code, name, w, xk in zip(pl['codes'], pl['names'], pl['w'], pl['exits']):
                    j = D['col'][code]
                    px = P[t, j]
                    sh = w * budget / (px * (1 + c))      # 수수료 포함 배정액 = w × NAV(t-1)
                    cash -= sh * px * (1 + c)
                    pos[j] = [sh, xk, pl, code, name]
                    if ledger:
                        orders.append(dict(event=pl['review'], code=code, name=name, side='BUY',
                                           decision_date=td[t].date().isoformat(), exec_date=td[t].date().isoformat(),
                                           price=px, qty=sh, notional=sh * px, cost=sh * px * c,
                                           info_source=INFO_SOURCE, info_public_date=pl['ann'],
                                           mcap_date=td[pl['sig']].date().isoformat(), planned_exit='', delayed_exit=0))
            # 3) 종가 평가 (가격 없는 날은 마지막 가격)
            hv = 0.0
            for j, (sh, xk, pl, code, name) in pos.items():
                px = P[t, j]
                if np.isnan(px):
                    px = last_px[j]
                last_px[j] = px
                hv += sh * px
            k = t - s_idx
            nav[k] = cash + hv
            expo[k] = hv / nav[k] if pos else 0.0
            npos[k] = len(pos)
            nav_prev = nav[k]
        ret = np.empty(T); ret[0] = nav[0] / 1.0 - 1; ret[1:] = nav[1:] / nav[:-1] - 1
        out[ck] = dict(nav=nav, ret=ret, expo=expo, npos=npos, orders=orders,
                       open_positions=[(pos[j][3], pos[j][2]['review']) for j in pos])
    return out


# ---------------------------------------------------------------- 지표
def sharpe(r):
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(252)) if sd > 0 else float('nan')


def perf(ret, cd_prev=None):
    ret = np.asarray(ret, float)
    nav = np.cumprod(1 + ret)
    d = dict(CAGR=nav[-1] ** (252 / len(ret)) - 1, Vol=ret.std(ddof=1) * np.sqrt(252),
             Sharpe_rf0=sharpe(ret), MDD=float((nav / np.maximum.accumulate(nav) - 1).min()), NAV_end=nav[-1])
    if cd_prev is not None:
        ex = ret - np.asarray(cd_prev) / 100 / 252
        d['Sharpe_CD91'] = float(ex.mean() / ret.std(ddof=1) * np.sqrt(252)) if ret.std(ddof=1) > 0 else float('nan')
    return d


def event_table(D, res, ck_list=('50bp', '80bp')):
    td, k2 = D['td'], D['k2'].to_numpy()
    s = td.get_loc(res['dates'][0])
    rows = []
    for rec in res['log']:
        row = dict(rec)
        pl = next((x for x in res['plans'] if x['review'] == rec['review']), None)
        if pl is not None:
            fx = max((x if x is not None else 10**9) for x in pl['exits'])
            end_i = s + len(res['dates']) - 1
            unc = fx > end_i
            fx_eff = min(fx, end_i)
            row['unclosed'] = int(unc)
            row['final_exit_date'] = td[fx_eff].date().isoformat()
            row['kospi200_ret'] = k2[fx_eff] / k2[pl['ie']] - 1
            for ck in ck_list:
                nav = res[ck]['nav']
                nav_sig = nav[pl['sig'] - s] if pl['sig'] >= s else 1.0
                row[f'pnl_{ck}'] = nav[fx_eff - s] / nav_sig - 1
                row[f'excess_vs_k200_{ck}'] = row[f'pnl_{ck}'] - row['kospi200_ret']
            row['max_weight'] = float(np.max(pl['w']))
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_table(D, res, ev):
    dates = res['dates']
    cdp = D['cd'].shift(1).reindex(dates).to_numpy()   # 전일 CD91
    k2 = D['k2']
    kr = (k2 / k2.shift(1) - 1).reindex(dates).to_numpy()
    first = D['td'].get_loc(dates[0])
    if first > 0:
        kr[0] = k2.iloc[first] / k2.iloc[first - 1] - 1
    rows = []
    traded = ev[ev.status == 'traded'] if len(ev) else ev
    for ck in ('50bp', '80bp'):
        r = res[ck]['ret']
        d = perf(r, cdp)
        d.update(series=f'strategy_{ck}', n_reviews_traded=len(traded),
                 win_rate=float((traded[f'pnl_{ck}'] > 0).mean()) if len(traded) else float('nan'),
                 avg_exposure=float(res[ck]['expo'].mean()),
                 n_single_stock_reviews=int((traded.n_positions == 1).sum()) if len(traded) else 0,
                 max_stock_weight=float(traded.max_weight.max()) if len(traded) else float('nan'))
        rows.append(d)
    d = perf(kr, cdp); d.update(series='KOSPI200_buy_hold', avg_exposure=1.0); rows.append(d)
    held = np.r_[0, res['50bp']['expo'][:-1]] > 0          # 전일 종가에 포지션이 있던 날
    d = perf(np.where(held, kr, 0.0), cdp); d.update(series='KOSPI200_same_days', avg_exposure=float(held.mean())); rows.append(d)
    cols = ['series', 'CAGR', 'Vol', 'Sharpe_CD91', 'Sharpe_rf0', 'MDD', 'NAV_end', 'n_reviews_traded',
            'win_rate', 'avg_exposure', 'n_single_stock_reviews', 'max_stock_weight']
    return pd.DataFrame(rows).reindex(columns=cols)


def write_outputs(D, res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    dr = pd.DataFrame(dict(date=res['dates'].strftime('%Y-%m-%d'),
                           ret_50bp=res['50bp']['ret'], nav_50bp=res['50bp']['nav'],
                           ret_80bp=res['80bp']['ret'], nav_80bp=res['80bp']['nav'],
                           gross_exposure=res['50bp']['expo'], n_positions=res['50bp']['npos']))
    dr.to_csv(os.path.join(out_dir, 'daily_returns.csv'), index=False, float_format='%.12g')
    for ck in ('50bp', '80bp'):
        pd.DataFrame(res[ck]['orders']).to_csv(os.path.join(out_dir, f'orders_{ck}.csv'), index=False, float_format='%.12g')
    ev = event_table(D, res)
    ev.to_csv(os.path.join(out_dir, 'event_pnl.csv'), index=False, float_format='%.12g')
    mt = metrics_table(D, res, ev)
    mt.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False, float_format='%.12g')
    return dr, ev, mt


def check_manifest(input_dir):
    base = os.path.basename(os.path.normpath(input_dir))
    for cand in (os.path.join(input_dir, 'MANIFEST.json'), os.path.join(os.path.dirname(os.path.abspath(input_dir)), 'MANIFEST.json')):
        if os.path.exists(cand):
            m = json.load(open(cand))
            res = {}
            for k, v in m.items():
                name = k.split('/', 1)[1] if k.startswith(base + '/') else (k if '/' not in k else None)
                if name is None:
                    continue
                fp = os.path.join(input_dir, name)
                ok = os.path.exists(fp) and hashlib.sha256(open(fp, 'rb').read()).hexdigest() == v['sha256']
                res[k] = bool(ok)
            return dict(manifest=cand, checked=res, all_ok=bool(res) and all(res.values()))
    return dict(manifest=None, checked={}, all_ok=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--period', default='oos', choices=['oos', 'is', 'custom'])
    ap.add_argument('--start'); ap.add_argument('--end')
    ap.add_argument('--params', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selected_params.json'))
    a = ap.parse_args()
    start, end = PERIODS.get(a.period, (a.start, a.end))
    if a.period == 'custom':
        start, end = a.start, a.end
    sp = json.load(open(a.params))
    p = sp['params']
    man = check_manifest(a.input)
    if man['all_ok'] is False:
        print('MANIFEST 불일치:', man, file=sys.stderr); sys.exit(2)
    D = load_inputs(a.input)
    res = simulate(D, p, start, end)
    dr, ev, mt = write_outputs(D, res, a.out)
    info = dict(params=p, selection_status=sp.get('status'), period=[start, end], input=os.path.abspath(a.input),
                manifest_check=man, open_positions_at_end=res['50bp']['open_positions'],
                output_sha256={f: hashlib.sha256(open(os.path.join(a.out, f), 'rb').read()).hexdigest()
                               for f in ['daily_returns.csv', 'orders_50bp.csv', 'orders_80bp.csv', 'event_pnl.csv', 'metrics.csv']})
    json.dump(info, open(os.path.join(a.out, 'run_info.json'), 'w'), ensure_ascii=False, indent=1)
    print(mt.to_string(index=False))


if __name__ == '__main__':
    main()
