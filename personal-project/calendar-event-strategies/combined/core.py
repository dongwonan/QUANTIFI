# ===== 실적 기대 전략 공통 계산 모듈 (IS/OOS 동일 코드) =====
import os, math, hashlib, json
import numpy as np, pandas as pd
from numba import njit, prange

REPORTS = ['연결재무제표기준영업(잠정)실적(공정공시)', '영업(잠정)실적(공정공시)']
METHODS = ['median', 'mean', 'wmean', 'trim', 'last', 'med3']
HISTS = [3, 5, 7]; LEADS = [5, 10, 15, 20, 25, 30]; EXITS = [1, 2, 3]
THS = [0.0, 0.025, 0.05, 0.075, 0.10]; TYPES = ['excess', 'raw']; LBS = [1, 2]
EARLYS = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1]; RETAILS = [0, 10, 20, 40]   # 0 = 없음
RN = [10, 20, 40]
BIG = 10**7
W_NEW = 0.10
COSTS = {'50bp': 0.0025, '80bp': 0.0040}   # 편도
KN_LAG = 40

def react_list():
    L = [(None, None, None)]
    for th in THS:
        for ty in range(2):
            for lb in range(2):
                L.append((th, ty, lb))
    return L
REACT = react_list()   # 21

def cand_params(cid):
    f = cid % 504; b = cid // 504
    rt = f % 4; ea = (f // 4) % 6; r = f // 24
    e = b % 3; l = (b // 3) % 6; h = (b // 18) % 3; m = b // 54
    return dict(m=m, h=h, l=l, e=e, r=r, ea=ea, rt=rt)

def cand_id(m, h, l, e, r, ea, rt):
    return ((((m * 3 + h) * 6 + l) * 3 + e) * 504) + (r * 6 + ea) * 4 + rt

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()

# ---------------- 입력 ----------------
def load_arrays(inp):
    cal = pd.read_csv(os.path.join(inp, 'calendar.csv'), parse_dates=['date'])
    cal = cal.loc[cal.trading_day == 1, 'date']
    k = pd.read_csv(os.path.join(inp, 'kospi200.csv'), parse_dates=['date']).set_index('date')['kospi200_close']
    pre = k.index[k.index < cal.iloc[0]]          # calendar.csv 이전 거래일은 KOSPI200 날짜로 확장
    dates = pd.DatetimeIndex(sorted(set(pre) | set(cal)))
    price = pd.read_parquet(os.path.join(inp, 'price_tr.parquet'))
    codes = [str(c) for c in price.columns]; price.columns = codes
    P = price.reindex(dates).to_numpy(np.float64)
    def rd(name):
        x = pd.read_parquet(os.path.join(inp, name)); x.columns = [str(c) for c in x.columns]
        return x.reindex(index=dates, columns=codes).to_numpy(np.float64)
    MC = rd('mcap.parquet'); RT = rd('retail.parquet') * 1e4; TV = rd('tv.parquet')
    cut = pd.read_csv(os.path.join(inp, 'top30_cutoff.csv'), parse_dates=['date']).set_index('date')['cutoff_mcap_mil']
    CUT = cut.reindex(dates).to_numpy(np.float64)
    K = k.reindex(dates).to_numpy(np.float64)
    cd = pd.read_csv(os.path.join(inp, 'cd91.csv'), parse_dates=['date']).set_index('date')['cd91_annual_pct']
    CD = cd.reindex(dates).ffill().to_numpy(np.float64)
    names = pd.read_csv(os.path.join(inp, 'code_name_current.csv'), dtype=str).set_index('code')['name'].to_dict()
    Pff = pd.DataFrame(P).ffill().to_numpy(np.float64)
    NV = next_valid(P)
    lb_ord = np.zeros((len(dates), 2), np.int64)
    for j, y in enumerate(LBS):
        lb_ord[:, j] = [(d - pd.DateOffset(years=y)).toordinal() for d in dates]
    ords = np.array([d.toordinal() for d in dates], np.int64)
    return dict(dates=dates, codes=codes, P=P, Pff=Pff, NV=NV, MC=MC, RT=RT, TV=TV, CUT=CUT, K=K, CD=CD,
                names=names, lb_ord=lb_ord, ords=ords, cal_start=cal.iloc[0])

@njit(cache=True)
def next_valid(P):
    T, N = P.shape
    NV = np.full((T, N), -1, np.int32)
    for s in range(N):
        nxt = -1
        for t in range(T - 1, -1, -1):
            if not np.isnan(P[t, s]):
                nxt = t
            NV[t, s] = nxt
    return NV

def load_events(inp, A):
    dates, codes = A['dates'], A['codes']; T = len(dates)
    d = pd.read_csv(os.path.join(inp, 'dart_I002_2005.csv') if os.path.exists(os.path.join(inp, 'dart_I002_2005.csv'))
                    else [os.path.join(inp, f) for f in os.listdir(inp) if f.startswith('dart_I002')][0], dtype=str)
    nm = d['report_nm'].fillna('').str.replace(r'\s+', '', regex=True)
    d = d[nm.isin(REPORTS) & (d['stock_code'].fillna('').str.len() == 6)].copy()
    d['pri'] = (nm[d.index] != REPORTS[0]).astype(int)                 # 연결 우선
    d['rdt'] = pd.to_datetime(d['rcept_dt'], format='%Y%m%d')
    d = d.sort_values(['stock_code', 'rdt', 'pri', 'rcept_no']).drop_duplicates(['stock_code', 'rdt'])
    d['q'] = d['rdt'].dt.to_period('Q')
    d = d.sort_values(['stock_code', 'rdt', 'pri', 'rcept_no']).drop_duplicates(['stock_code', 'q'])
    # 거래일 달력이 분기 첫날부터 확인되는 분기만 사용 (IS: 2005년, 2006Q1 제외)
    qstart = d['q'].dt.start_time
    d = d[qstart >= dates[0]].copy()
    d['a'] = np.searchsorted(dates.values, d['rdt'].values, 'left')
    d.loc[d['a'] >= T, 'a'] = BIG                                       # 달력 밖 접수: 미관측
    d['qs'] = np.searchsorted(dates.values, d['q'].dt.start_time.values, 'left')
    d['offset'] = d['a'] - d['qs']
    d['year'] = d['q'].dt.year; d['qnum'] = d['q'].dt.quarter
    cidx = {c: i for i, c in enumerate(codes)}
    d['sidx'] = d['stock_code'].map(cidx).fillna(-1).astype(int)
    d = d.sort_values(['stock_code', 'year', 'qnum']).reset_index(drop=True)
    return d[['stock_code', 'sidx', 'rcept_no', 'rdt', 'report_nm', 'q', 'year', 'qnum', 'a', 'qs', 'offset']]

# ---------------- 예상 발표일 ----------------
@njit(cache=True)
def _median(x):
    y = np.sort(x); n = len(y)
    if n % 2 == 1:
        return y[n // 2]
    return 0.5 * (y[n // 2 - 1] + y[n // 2])

@njit(cache=True)
def rep_value(off, yrs, qyear, method):
    n = len(off)
    if method == 0:
        return _median(off)
    if method == 1:
        return off.mean()
    if method == 2:
        w = np.exp(-(qyear - yrs) / 2.0)
        return (w * off).sum() / w.sum()
    if method == 3:
        if n < 4:
            return _median(off)
        return (off.sum() - off.max() - off.min()) / (n - 2)
    if method == 4:
        return off[n - 1]
    return _median(off[n - 3:])

@njit(cache=True)
def _plans_kernel(g_start, g_end, off, yrs, qyear, method):
    G = len(g_start); out = np.full(G, np.nan)
    for g in range(G):
        a, b = g_start[g], g_end[g]
        if b - a >= 3:
            out[g] = rep_value(off[a:b].astype(np.float64), yrs[a:b].astype(np.float64), qyear, method)
    return out

def plan_quarters(first, last):
    return pd.period_range(first, last, freq='Q')

def build_plans(ev, A, method, H, quarters):
    """분기별·종목별 계획: d(예상 발표 거래일 인덱스), early_pct, 그 분기 실제 발표 a"""
    dates = A['dates']; T = len(dates)
    evq = ev.set_index(['stock_code', 'q'])['a']
    out = []
    for qi, q in enumerate(quarters):
        qs = int(np.searchsorted(dates.values, np.datetime64(q.start_time), 'left'))
        if qs >= T:
            continue
        kn = qs - KN_LAG
        sub = ev[(ev.qnum == q.quarter) & (ev.year >= q.year - H) & (ev.a <= kn)]
        if len(sub) == 0:
            continue
        sub = sub.sort_values(['stock_code', 'year'])
        codes_arr = sub.stock_code.to_numpy()
        brk = np.r_[0, np.flatnonzero(codes_arr[1:] != codes_arr[:-1]) + 1, len(sub)]
        rep = _plans_kernel(brk[:-1], brk[1:], sub.offset.to_numpy(np.float64), sub.year.to_numpy(np.float64), float(q.year), method)
        ok = ~np.isnan(rep)
        g = pd.DataFrame({'stock_code': codes_arr[brk[:-1]][ok], 'sidx': sub.sidx.to_numpy()[brk[:-1]][ok], 'rep': rep[ok]})
        g['d'] = qs + np.floor(g.rep + 0.5).astype(np.int64)
        g['early_pct'] = g['d'].rank(method='average', pct=True)
        # 사용 이력 중 가장 늦은 접수일 (정보 공개일 기록용)
        last_hist = sub.groupby('stock_code')['rdt'].max()
        g['hist_last_rcept'] = g.stock_code.map(last_hist)
        g['n_hist'] = g.stock_code.map(sub.groupby('stock_code').size())
        g['q'] = q; g['qi'] = qi; g['qs'] = qs; g['kn'] = kn
        aq = [evq.get((c, q), BIG) for c in g.stock_code]
        g['aq'] = np.array(aq, np.int64)
        out.append(g)
    return pd.concat(out, ignore_index=True)

# ---------------- 반응 (past_score) ----------------
def build_reactions(ev, A):
    P, K, ords = A['P'], A['K'], A['ords']; T = len(A['dates'])
    e = ev[(ev.sidx >= 0) & (ev.a >= 1) & (ev.a + 1 < T)].copy()
    a = e.a.to_numpy(); s = e.sidx.to_numpy()
    p1 = P[a + 1, s]; p0 = P[a - 1, s]
    raw = p1 / p0 - 1
    ex = p1 / p0 - K[a + 1] / K[a - 1]
    e['react_raw'] = raw; e['react_ex'] = ex; e['pub'] = a + 1; e['pub_ord'] = ords[a + 1]
    e = e.sort_values(['sidx', 'pub'])
    N = len(A['codes'])
    ptr = np.zeros(N + 1, np.int64)
    cnt = np.bincount(e.sidx.to_numpy(), minlength=N); ptr[1:] = np.cumsum(cnt)
    return dict(ptr=ptr, pub=e.pub.to_numpy(np.int64), pub_ord=e.pub_ord.to_numpy(np.int64),
                rx=np.stack([e.react_ex.to_numpy(np.float64), e.react_raw.to_numpy(np.float64)], 1),
                rdt_ord=np.array([x.toordinal() for x in e.rdt], np.int64), q=e.q.astype(str).to_numpy())

@njit(cache=True)
def _past_scores(sidx, si, ptr, pub, pub_ord, rx, lb_ord):
    n = len(sidx); out = np.full((n, 4), np.nan); last_used = np.full((n, 4), -1, np.int64)
    for i in range(n):
        s = sidx[i]
        for k in range(ptr[s], ptr[s + 1]):
            if pub[k] > si[i]:
                break
            for ty in range(2):
                v = rx[k, ty]
                if np.isnan(v):
                    continue
                for lb in range(2):
                    if pub_ord[k] >= lb_ord[si[i], lb]:
                        j = ty * 2 + lb
                        if np.isnan(out[i, j]) or v > out[i, j]:
                            out[i, j] = v
                        last_used[i, j] = k
    return out, last_used

@njit(cache=True)
def _retail(sidx, si, RT, TV, Ns):
    n = len(sidx); out = np.full((n, len(Ns)), np.nan)
    for i in range(n):
        s = sidx[i]
        for j in range(len(Ns)):
            N = Ns[j]; sr = 0.0; st = 0.0; obs = 0
            for t in range(si[i] - N + 1, si[i] + 1):
                if t < 0:
                    continue
                r = RT[t, s]; v = TV[t, s]
                if not np.isnan(r) and not np.isnan(v):
                    sr += r; st += v; obs += 1
            if obs >= 0.75 * N and st > 0:
                out[i, j] = sr / st
    return out

# ---------------- 매매 목록 ----------------
def build_trades(plans, A, R, LEAD, EXIT, start_idx, end_idx):
    P, MC, CUT, NV = A['P'], A['MC'], A['CUT'], A['NV']
    p = plans[plans.sidx >= 0]
    d = p.d.to_numpy(np.int64); s = p.sidx.to_numpy(np.int64)
    en = d - LEAD; si = en - 1; pex = d - EXIT
    ok = (en >= start_idx) & (en <= end_idx) & (p.kn.to_numpy() < si) & (en < pex) & (p.aq.to_numpy() + 1 > si) & (si >= 0)
    p = p[ok].copy(); en = en[ok]; si = si[ok]; pex = pex[ok]; s = s[ok]
    ok2 = ~np.isnan(P[si, s]) & (MC[si, s] >= CUT[si])            # 조건 4, 5 (유니버스)
    p = p[ok2].copy(); en = en[ok2]; si = si[ok2]; pex = pex[ok2]; s = s[ok2]
    p['en'] = en; p['si'] = si; p['pex'] = pex
    p['entry_ok'] = ~np.isnan(P[en, s])                            # 진입일 가격 없으면 건너뜀
    aq = p.aq.to_numpy()
    tgt = np.minimum(pex, aq + 1)
    p['exit_reason'] = np.where(aq + 1 < pex, 'announce', 'planned')
    p['exit_target'] = tgt
    ex = np.full(len(p), -1, np.int64)
    inr = tgt <= end_idx
    nv = np.full(len(p), -1, np.int64)
    nv[inr] = NV[tgt[inr], s[inr]]
    ex = np.where(inr & (nv >= 0) & (nv <= end_idx), nv, -1)
    p['ex'] = ex
    p['exit_delayed'] = (ex >= 0) & (ex > tgt)
    ps, lu = _past_scores(s, si, R['ptr'], R['pub'], R['pub_ord'], R['rx'], A['lb_ord'])
    for j in range(4):
        p[f'ps{j}'] = ps[:, j]
    rr = _retail(s, si, A['RT'], A['TV'], np.array(RN, np.int64))
    for j, N in enumerate(RN):
        p[f'r{N}'] = rr[:, j]
    for j in range(4):
        p[f'ps_last_k{j}'] = lu[:, j]
    p = p[p.entry_ok].sort_values(['en', 'sidx']).reset_index(drop=True)
    return p

def trade_arrays(tr):
    return (tr.en.to_numpy(np.int64), tr.ex.to_numpy(np.int64), tr.sidx.to_numpy(np.int64),
            tr.early_pct.to_numpy(np.float64), tr[['ps0', 'ps1', 'ps2', 'ps3']].to_numpy(np.float64),
            tr[['r10', 'r20', 'r40']].to_numpy(np.float64), tr.qi.to_numpy(np.int64))

# ---------------- 필터 ----------------
REACT_TH_ARR = np.array([np.nan] + [r[0] for r in REACT[1:]])
REACT_COL_ARR = np.array([-1] + [r[1] * 2 + r[2] for r in REACT[1:]], np.int64)
EARLY_ARR = np.array(EARLYS); RETAIL_COL = np.array([-1, 0, 1, 2], np.int64)

@njit(cache=True)
def make_mask(f, ep, ps, rr, react_th, react_col, early_arr, retail_col):
    rt = f % 4; ea = (f // 4) % 6; r = f // 24
    n = len(ep); use = np.empty(n, np.bool_)
    E = early_arr[ea]; th = react_th[r]; rc = react_col[r]; rcol = retail_col[rt]
    for i in range(n):
        u = ep[i] <= E
        if u and rc >= 0:
            v = ps[i, rc]
            u = (not np.isnan(v)) and v >= th
        if u and rcol >= 0:
            v = rr[i, rcol]
            u = (not np.isnan(v)) and v > 0
        use[i] = u
    return use

# ---------------- 포트폴리오 시뮬레이션 ----------------
@njit(cache=True)
def simulate(en, ex, sidx, use, P, Pff, start, end, cb, cs, w):
    n = len(en); D = end - start + 1
    ret = np.zeros(D); navs = np.zeros(D); expo = np.zeros(D); npos = np.zeros(D, np.int64); cash_arr = np.zeros(D)
    qty = np.zeros(n); bcost = np.zeros(n); scost = np.zeros(n); scale = np.zeros(n)
    active = np.empty(n, np.int64); na = 0
    cash = 1.0; navp = 1.0; j = 0
    while j < n and en[j] < start:
        j += 1
    for t in range(start, end + 1):
        cashp = cash
        j0 = j; cnt = 0
        while j < n and en[j] == t:
            if use[j]:
                cnt += 1
            j += 1
        if cnt > 0:
            tot = cnt * w * navp
            if cashp >= tot:
                sc = 1.0
            elif cashp > 0:
                sc = cashp / tot
            else:
                sc = 0.0
            if sc > 0:
                for k in range(j0, j):
                    if use[k]:
                        o = w * navp * sc
                        notional = o / (1.0 + cb)
                        qty[k] = notional / P[t, sidx[k]]
                        bcost[k] = o - notional
                        scale[k] = sc
                        cash -= o
                        active[na] = k; na += 1
        m = 0; val = 0.0
        for ii in range(na):
            k = active[ii]
            if ex[k] == t:
                g = qty[k] * P[t, sidx[k]]
                scost[k] = g * cs
                cash += g - g * cs
            else:
                active[m] = k; m += 1
                val += qty[k] * Pff[t, sidx[k]]
        na = m
        nav = cash + val
        i = t - start
        ret[i] = nav / navp - 1.0; navs[i] = nav; expo[i] = val / nav; npos[i] = na; cash_arr[i] = cash
        navp = nav
    return ret, navs, expo, npos, cash_arr, qty, bcost, scost, scale

@njit(cache=True)
def stats(ret, navs, bounds):
    D = len(ret)
    mu = ret.mean(); sd = ret.std() * math.sqrt(D / (D - 1.0)) if D > 1 else 0.0
    out = np.full(8, np.nan)
    out[0] = mu / sd * math.sqrt(252.0) if sd > 0 else np.nan
    for b in range(3):
        x = ret[bounds[b]:bounds[b + 1]]; L = len(x)
        if L > 1:
            s2 = x.std() * math.sqrt(L / (L - 1.0))
            if s2 > 0:
                out[1 + b] = x.mean() / s2 * math.sqrt(252.0)
    out[4] = navs[D - 1] ** (252.0 / D) - 1.0
    out[5] = sd * math.sqrt(252.0)
    pk = 1.0; mdd = 0.0
    for i in range(D):
        if navs[i] > pk:
            pk = navs[i]
        dd = navs[i] / pk - 1.0
        if dd < mdd:
            mdd = dd
    out[6] = mdd
    out[7] = mu / sd if sd > 0 else np.nan     # 일간 SR (DSR용)
    return out

NF = 10   # [n_exec, sharpe, sub1, sub2, sub3, cagr, vol, mdd, sr_daily, mean_expo]
@njit(parallel=True, cache=True)
def grid_kernel(fs, en, ex, sidx, ep, ps, rr, P, Pff, start, end, cb, cs, w, bounds,
                react_th, react_col, early_arr, retail_col):
    F = len(fs); out = np.full((F, NF), np.nan)
    for ii in prange(F):
        use = make_mask(fs[ii], ep, ps, rr, react_th, react_col, early_arr, retail_col)
        ret, navs, expo, npos, cash_arr, qty, bc, sc, scl = simulate(en, ex, sidx, use, P, Pff, start, end, cb, cs, w)
        st = stats(ret, navs, bounds)
        out[ii, 0] = (qty > 0).sum()
        out[ii, 1:9] = st
        out[ii, 9] = expo.mean()
    return out

@njit(parallel=True, cache=True)
def loo_kernel(fs, qex, en, ex, sidx, ep, ps, rr, qi, P, Pff, start, end, cb, cs, w, bounds,
               react_th, react_col, early_arr, retail_col):
    """fs[i] 필터를 쓰고 계획 분기 qex[i]의 매매를 뺀 뒤 재시뮬 -> 전체 Sharpe"""
    F = len(fs); out = np.full(F, np.nan)
    for ii in prange(F):
        use = make_mask(fs[ii], ep, ps, rr, react_th, react_col, early_arr, retail_col)
        for k in range(len(use)):
            if qi[k] == qex[ii]:
                use[k] = False
        ret, navs, expo, npos, cash_arr, qty, bc, sc, scl = simulate(en, ex, sidx, use, P, Pff, start, end, cb, cs, w)
        st = stats(ret, navs, bounds)
        out[ii] = st[0]
    return out

# ---------------- 단일 후보 실행 + 산출물 (IS 보고 / OOS 공용) ----------------
def run_candidate(inp, cid, start_date, end_date, q_first=None, q_last=None):
    pr = cand_params(cid)
    A = load_arrays(inp); ev = load_events(inp, A); R = build_reactions(ev, A)
    dates = A['dates']
    start = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(start_date)), 'left'))
    end = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(end_date)), 'right')) - 1
    q_first = q_first or pd.Period(dates[start], 'Q'); q_last = q_last or pd.Period(dates[end], 'Q')
    quarters = plan_quarters(q_first, q_last)
    plans = build_plans(ev, A, pr['m'], HISTS[pr['h']], quarters)
    tr = build_trades(plans, A, R, LEADS[pr['l']], EXITS[pr['e']], start, end)
    en, ex, sidx, ep, ps, rr, qi = trade_arrays(tr)
    f = cid % 504
    use = make_mask(f, ep, ps, rr, REACT_TH_ARR, REACT_COL_ARR, EARLY_ARR, RETAIL_COL)
    sims = {}
    for c, cc in COSTS.items():
        sims[c] = simulate(en, ex, sidx, use, A['P'], A['Pff'], start, end, cc, cc, W_NEW)
    return dict(A=A, ev=ev, R=R, plans=plans, tr=tr, use=use, sims=sims, start=start, end=end, params=pr, cid=cid, quarters=quarters)

def describe_params(cid):
    p = cand_params(cid); r = REACT[p['r']]
    return dict(cand_id=cid, METHOD=METHODS[p['m']], HIST_YEARS=HISTS[p['h']], LEAD=LEADS[p['l']], EXIT_K=EXITS[p['e']],
                REACT_TH='none' if r[0] is None else r[0], REACT_TYPE='' if r[0] is None else TYPES[r[1]],
                REACT_LOOKBACK_Y='' if r[0] is None else LBS[r[2]], EARLY_PCT_MAX=EARLYS[p['ea']],
                RETAIL_N='none' if RETAILS[p['rt']] == 0 else RETAILS[p['rt']])

def make_outputs(run, outdir):
    os.makedirs(outdir, exist_ok=True)
    A = run['A']; dates = A['dates']; P, Pff, K, CD = A['P'], A['Pff'], A['K'], A['CD']
    start, end = run['start'], run['end']; D = dates[start:end + 1]
    tr = run['tr']; use = run['use']; pr = run['params']; R = run['R']; names = A['names']
    rcol = REACT_COL_ARR[pr['r']]
    ds = lambda i: dates[i].strftime('%Y-%m-%d')
    orders_all = {}; tp_all = {}
    for c, sim in run['sims'].items():
        ret, navs, expo, npos, cash_arr, qty, bc, sc, scl = sim
        rows = []; tps = []
        for i in np.flatnonzero(use):
            t = tr.iloc[i]; code = A['codes'][t.sidx]; nm = names.get(code, '')
            src_dates = [t.hist_last_rcept]
            src = f'DART 잠정실적 이력({int(t.n_hist)}건, 예상일)'
            if rcol >= 0:
                k = int(t[f'ps_last_k{rcol}'])
                if k >= 0:
                    src_dates.append(pd.Timestamp.fromordinal(int(R['rdt_ord'][k])))
                src += '; DART 과거 발표 반응(past_score)'
            src += '; 가격·시가총액·top30 컷오프(si)'
            if RETAILS[pr['rt']]:
                src += f'; 개인순매수·거래대금 {RETAILS[pr["rt"]]}일(si)'
            ipd = max(src_dates)
            if qty[i] <= 0:
                rows.append(dict(event=str(t.q), code=code, name=nm, side='BUY_SKIPPED_NO_CASH', decision_date=ds(t.si), exec_date=ds(t.en),
                                 price=P[t.en, t.sidx], qty=0.0, notional=0.0, cost=0.0, scale=0.0, info_source=src,
                                 info_public_date=ipd.strftime('%Y-%m-%d'), info_market_date=ds(t.si), note=''))
                continue
            bp = P[t.en, t.sidx]; notional = qty[i] * bp
            rows.append(dict(event=str(t.q), code=code, name=nm, side='BUY', decision_date=ds(t.si), exec_date=ds(t.en), price=bp,
                             qty=qty[i], notional=notional, cost=bc[i], scale=scl[i], info_source=src,
                             info_public_date=ipd.strftime('%Y-%m-%d'), info_market_date=ds(t.si), note=''))
            if t.ex >= 0:
                sp = P[t.ex, t.sidx]
                if t.exit_reason == 'announce':
                    aq = int(t.aq); dec = ds(aq + 1)
                    evr = run['ev']; rr_ = evr[(evr.stock_code == code) & (evr.q == t.q)]
                    s_src = 'DART 잠정실적 발표(해당 분기) 공개 → 청산'; s_ipd = rr_.rdt.iloc[0].strftime('%Y-%m-%d')
                else:
                    dec = ds(t.si); s_src = '계획 청산일(예상일-EXIT_K), 진입 시 확정'; s_ipd = ipd.strftime('%Y-%m-%d')
                note = ('청산일 가격 없음→다음 가격일 청산' if t.exit_delayed else '') + ('; 진입일=청산일' if t.ex == t.en else '')
                rows.append(dict(event=str(t.q), code=code, name=nm, side='SELL', decision_date=dec, exec_date=ds(t.ex), price=sp,
                                 qty=qty[i], notional=qty[i] * sp, cost=sc[i], scale=np.nan, info_source=s_src,
                                 info_public_date=s_ipd, info_market_date='', note=note.strip('; ')))
                val_end = qty[i] * sp - sc[i]; open_ = False; xi = t.ex
            else:
                val_end = qty[i] * Pff[end, t.sidx]; open_ = True; xi = end
            outlay = notional + bc[i]
            k200 = K[xi] / K[t.en] - 1
            tps.append(dict(event=str(t.q), code=code, name=nm, entry_date=ds(t.en), exit_date=ds(xi), outlay=outlay, pnl=val_end - outlay,
                            ret=val_end / outlay - 1, k200_ret=k200, excess=val_end / outlay - 1 - k200, exit_reason=t.exit_reason,
                            unclosed=open_, expected_date_idx_offset=int(t.d - t.en)))
        od = pd.DataFrame(rows); od.to_csv(os.path.join(outdir, f'orders_{c}.csv'), index=False)
        orders_all[c] = od; tp_all[c] = pd.DataFrame(tps)
    s50, s80 = run['sims']['50bp'], run['sims']['80bp']
    daily = pd.DataFrame(dict(date=D.strftime('%Y-%m-%d'), ret_50bp=s50[0], nav_50bp=s50[1], ret_80bp=s80[0], nav_80bp=s80[1],
                              gross_exposure=s50[2], n_positions=s50[3], gross_exposure_80bp=s80[2], n_positions_80bp=s80[3]))
    daily.to_csv(os.path.join(outdir, 'daily_returns.csv'), index=False)
    tp = tp_all['50bp']; tp.to_csv(os.path.join(outdir, 'trade_pnl_50bp.csv'), index=False); tp_all['80bp'].to_csv(os.path.join(outdir, 'trade_pnl_80bp.csv'), index=False)
    evp = []
    for c in COSTS:
        t = tp_all[c]
        if len(t) == 0:
            continue
        g = t.groupby('event')
        e = pd.DataFrame(dict(cost=c, n_stocks=g.size(), outlay=g.outlay.sum(), pnl=g.pnl.sum(), n_unclosed=g.unclosed.sum()))
        e['ret'] = e.pnl / e.outlay
        e['k200_ret_weighted'] = g.apply(lambda x: (x.outlay * x.k200_ret).sum() / x.outlay.sum())
        e['excess_vs_k200'] = e.ret - e.k200_ret_weighted; e['unclosed'] = e.n_unclosed > 0
        evp.append(e.reset_index())
    ep_df = pd.concat(evp) if evp else pd.DataFrame()
    ep_df.to_csv(os.path.join(outdir, 'event_pnl.csv'), index=False)
    # metrics
    kr = K[start:end + 1] / K[start - 1:end] - 1
    rf = CD[start - 1:end] / 100 / 252
    held_prev = np.r_[0, s50[3][:-1]] > 0
    def met(r, nav, name, ntr=np.nan, nev=np.nan, win=np.nan, win_ev=np.nan, expo=np.nan):
        n = len(r); sd = r.std(ddof=1); pk = np.maximum.accumulate(nav)
        return dict(series=name, CAGR=nav[-1] ** (252 / n) - 1, Vol=sd * np.sqrt(252), Sharpe_CD91=(r - rf).mean() / (r - rf).std(ddof=1) * np.sqrt(252),
                    Sharpe_rf0=r.mean() / sd * np.sqrt(252), MDD=(nav / pk - 1).min(), n_days=n, n_trades=ntr, n_events=nev,
                    win_rate_trades=win, win_rate_events=win_ev, mean_exposure=expo, final_nav=nav[-1])
    M = []
    for c in COSTS:
        s = run['sims'][c]; t = tp_all[c]; e = ep_df[ep_df.cost == c] if len(ep_df) else ep_df
        M.append(met(s[0], s[1], f'strategy_{c}', len(t), len(e), (t.pnl > 0).mean() if len(t) else np.nan,
                     (e.pnl > 0).mean() if len(e) else np.nan, s[2].mean()))
    M.append(met(kr, np.cumprod(1 + kr), 'KOSPI200_buy_hold'))
    ks = np.where(held_prev, kr, 0.0)
    M.append(met(ks, np.cumprod(1 + ks), 'KOSPI200_same_days(전일 보유 포지션 있는 날만 100%)', expo=held_prev.mean()))
    mdf = pd.DataFrame(M); mdf.to_csv(os.path.join(outdir, 'metrics.csv'), index=False)
    return dict(orders=orders_all, daily=daily, trade_pnl=tp_all, event_pnl=ep_df, metrics=mdf)

def audit_orders(od, dates):
    """주문 단위 정보 시점 자동 대조"""
    di = {d.strftime('%Y-%m-%d'): i for i, d in enumerate(dates)}
    def nexttd(s):
        return int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(s)), 'left'))
    bad = []
    for r in od.itertuples():
        dec = di[r.decision_date]; exe = di[r.exec_date]
        # DART 날짜 정보: 접수일 다음 거래일부터 사용 -> 사용 가능일 <= 결정일
        usable = nexttd(r.info_public_date) + 1          # 설명서: a(접수일 이후 첫 거래일)+1 부터 사용
        ok = usable <= dec and dec <= exe
        if r.side.startswith('BUY'):
            ok = ok and di[r.info_market_date] <= dec and dec < exe
        if not ok:
            bad.append(r.Index)
    return bad

def reconcile(od, daily, A, start, end):
    """원장(주문)만으로 NAV 재계산"""
    dates = A['dates']; codes = {c: i for i, c in enumerate(A['codes'])}; Pff = A['Pff']
    di = {d.strftime('%Y-%m-%d'): i for i, d in enumerate(dates)}
    flows = np.zeros(len(dates)); pos = {}
    ev = od[od.side.isin(['BUY', 'SELL'])]
    chg = {}
    for r in ev.itertuples():
        t = di[r.exec_date]; s = codes[r.code]
        if r.side == 'BUY':
            flows[t] -= r.notional + r.cost; chg.setdefault(t, []).append((s, r.qty))
        else:
            flows[t] += r.notional - r.cost; chg.setdefault(t, []).append((s, -r.qty))
    cash = 1.0; nav = []
    for t in range(start, end + 1):
        cash += flows[t]
        for s, q in chg.get(t, []):
            pos[s] = pos.get(s, 0.0) + q
        val = sum(q * Pff[t, s] for s, q in pos.items() if abs(q) > 1e-15)
        nav.append(cash + val)
    return np.array(nav)
