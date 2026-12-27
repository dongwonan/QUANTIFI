#!/usr/bin/env python3
"""한미 연합훈련 방산 전략 엔진 (설명서 02 v4, 공통규칙 v3 + 수정 2026-11-26).
IS 계산과 OOS 실행(run_oos.py로 동결)에 같은 코드를 쓴다.
사용: python run_oos.py --input oos_input --out results_oos [--params params.json] [--start 2023-01-01 --end 2026-11-20]
"""
import argparse, hashlib, json, math, os, sys
import numpy as np, pandas as pd

# ------------------------------------------------------------------ 규칙(3-1절)
SEED = {"봄": pd.Timestamp("2009-03-09"), "여름": pd.Timestamp("2009-08-17")}
BASE_MONTH = {"봄": 3, "여름": 8}
CANCEL_STATUS = "취소·연기"
SHARE_TH = 50.0
COSTS = {"50bp": 0.0025, "80bp": 0.0040}   # 편도


def first_monday(y, m):
    d = pd.Timestamp(year=y, month=m, day=1)
    return d + pd.Timedelta(days=(7 - d.weekday()) % 7)


def rel_ordinal(d, season):
    fm = first_monday(d.year, BASE_MONTH[season])
    return int(((d - pd.Timedelta(days=d.weekday())) - fm).days // 7) + 1


def raw_p(rule, year, season, events):
    if rule.startswith("C_s"):
        return first_monday(year, 3) + pd.Timedelta(weeks=int(rule[3:]) - 1)
    if rule == "C_A16":
        d = pd.Timestamp(year=year, month=8, day=16)
        return d + pd.Timedelta(days=(7 - d.weekday()) % 7)
    if rule.startswith("C_u"):
        return first_monday(year, 8) + pd.Timedelta(weeks=int(rule[3:]) - 1)
    ev = events[(events.season == season) & (events.year < year) & (events.status != CANCEL_STATUS)]
    hist = [SEED[season]] + sorted(pd.to_datetime(ev.start).tolist())
    if rule == "H1":
        return hist[-1] + pd.Timedelta(weeks=52 * (year - hist[-1].year))
    if rule == "H3":
        med = float(np.median([rel_ordinal(d, season) for d in hist[-3:]]))
        return first_monday(year, BASE_MONTH[season]) + pd.Timedelta(weeks=int(med) - 1)
    raise ValueError(rule)


# ------------------------------------------------------------------ 데이터
class Data:
    def __init__(self, inp, start, end, drop_quality=False):
        cal = pd.read_csv(f"{inp}/calendar.csv")
        if "trading_day" in cal:
            cal = cal[cal.trading_day == 1]
        self.td = pd.DatetimeIndex(sorted(pd.to_datetime(cal.date)))
        rd = lambda f: pd.read_parquet(f"{inp}/{f}").pipe(lambda x: x.set_axis(pd.to_datetime(x.index))).reindex(self.td)
        self.px = rd("price_tr.parquet")          # 거래일만 사용(비거래일 행은 무시)
        self.mc = rd("mcap.parquet")
        self.codes = list(self.px.columns)
        cut = pd.read_csv(f"{inp}/top30_cutoff.csv", parse_dates=["date"]).set_index("date").cutoff_mcap_mil
        self.cut = cut.reindex(self.td).values
        self.ev = pd.read_csv(f"{inp}/drill_events.csv")
        self.ev["year"] = pd.to_datetime(self.ev.start).dt.year if "year" not in self.ev else self.ev.year
        sh = pd.read_csv(f"{inp}/defense_share_by_fy.csv", dtype={"code": str})
        if drop_quality:
            sh = sh[sh.quality_flag.isna()]
        sh["filed_date"] = pd.to_datetime(sh.filed_date)
        self.sh = sh
        k = pd.read_csv(f"{inp}/kospi200.csv", parse_dates=["date"]).set_index("date").kospi200_close
        self.k200 = k.reindex(self.td).values
        cd = pd.read_csv(f"{inp}/cd91.csv", parse_dates=["date"]).set_index("date").cd91_annual_pct.sort_index()
        self.cd91 = cd.reindex(self.td, method="ffill").values   # 거래일 기준 최신값
        nm = pd.read_csv(f"{inp}/code_name_current.csv", dtype=str).set_index("code").name
        self.names = {c: nm.get(c, c) for c in self.codes}
        self.s_i = int(self.td.searchsorted(pd.Timestamp(start), "left"))
        self.e_i = int(self.td.searchsorted(pd.Timestamp(end), "right")) - 1
        self.pos = {d: i for i, d in enumerate(self.td)}
        self.pxv = self.px.values
        self.pxff = self.px.ffill().values      # 보유 중 가격 없음 → 직전 종가로 평가
        self.mcv = self.mc.values
        self.y0, self.y1 = pd.Timestamp(start).year, pd.Timestamp(end).year

    def next_td(self, d):          # 날짜만 있는 정보: 다음 거래일부터
        return int(self.td.searchsorted(pd.Timestamp(d), "right"))

    def on_or_after(self, d):      # 휴장이면 다음 거래일
        return int(self.td.searchsorted(pd.Timestamp(d), "left"))


def intraday(src):
    s = "" if pd.isna(src) else str(src)
    return ("오전" in s) or ("장중" in s)


# ------------------------------------------------------------------ 일정(3-3절, 4절)
def schedule(D, ev, rules, LEAD, EXIT, ANN):
    out = []
    for _, x in D.ev.sort_values("start").iterrows():
        y = int(x.year)
        if y < D.y0 or y > D.y1:
            continue
        rec = dict(event=f"{y}_{x.season}", season=x.season, name=x["name"], status=x.status, start=x.start,
                   announce=x.announce if pd.notna(x.announce) else None,
                   cancel_announce=x.cancel_announce if pd.notna(x.cancel_announce) else None)
        try:
            p_rule = D.on_or_after(raw_p(rules[x.season], y, x.season, D.ev))
        except Exception as e:
            rec.update(skip=f"p 계산 불가: {e}"); out.append(rec); continue
        if p_rule >= len(D.td):
            rec.update(skip="달력 밖"); out.append(rec); continue
        start_i = D.on_or_after(x.start)
        ann_i = D.next_td(x.announce) if pd.notna(x.announce) else None
        if pd.notna(x.cancel_announce):
            ca = pd.Timestamp(x.cancel_announce)
            can_i = D.on_or_after(ca) if (intraday(x.cancel_source) and ca in D.pos) else D.next_td(ca)
        else:
            can_i = None
        rec.update(p_rule=D.td[p_rule].date(), ann_usable=D.td[ann_i].date() if ann_i is not None and ann_i < len(D.td) else None,
                   cancel_usable=D.td[can_i].date() if can_i is not None and can_i < len(D.td) else None)
        p_used, entry, ann_applied = p_rule, p_rule - LEAD, False
        if ANN == "ann" and ann_i is not None and ann_i <= entry:
            p_used, entry, ann_applied = start_i, start_i - LEAD, True
            if entry < ann_i:
                entry = ann_i          # 공개 다음 거래일로 미룸
        rec.update(p_used=D.td[p_used].date(), ann_applied=ann_applied)
        if entry < D.s_i + 1 or entry > D.e_i:
            rec.update(skip="진입일이 기간 밖", entry_plan=D.td[entry].date() if 0 <= entry < len(D.td) else None)
            out.append(rec); continue
        rec["entry_plan"] = D.td[entry].date()
        if can_i is not None and can_i <= entry:
            rec.update(skip="진입 전 취소·연기 공개"); out.append(rec); continue
        if ann_i is not None and ann_i <= entry and start_i <= entry + 1:
            rec.update(skip="진입 시점에 이미 시작했거나 다음 날 시작 확정"); out.append(rec); continue
        ex, why = None, None
        for d in range(entry + 1, D.e_i + 1):
            if can_i is not None and can_i <= d:
                ex, why = d, "취소·연기 공개"; break
            known = ann_i is not None and ann_i <= d
            E = start_i if known else p_used
            if d >= E + EXIT:
                ex = d
                why = ("E=실제 시작일" if known else "E=예상일 p") + ("" if d == E + EXIT else " (공개가 늦어 공개일 청산)")
                break
        rec.update(entry_i=entry, exit_i=ex, entry=D.td[entry].date(), exit=D.td[ex].date() if ex is not None else None,
                   exit_reason=why if ex is not None else "기간 말 미청산", open=ex is None, start_i=start_i,
                   ann_i=ann_i, can_i=can_i, p_used_i=p_used)
        out.append(rec)
    return out


# ------------------------------------------------------------------ 종목군(5절)과 비중(6절)
def eligible(D, entry, universe):
    s = entry - 1
    sd = D.td[s]
    keep, excl30, noentry = [], [], []
    for c, g in D.sh.groupby("code"):
        g = g[g.filed_date < sd]
        if g.empty or c not in D.codes:
            continue
        r = g.loc[g.fy.idxmax()]
        if r.defense_share_pct < SHARE_TH:
            continue
        j = D.codes.index(c)
        m = D.mcv[s, j]
        if not (np.isfinite(D.pxv[s, j]) and np.isfinite(m) and m > 0):
            continue
        if universe == "U30" and not (m >= D.cut[s]):
            excl30.append(c); continue
        if not np.isfinite(D.pxv[entry, j]):
            noentry.append(c); continue
        keep.append(dict(code=c, j=j, mcap=m, fy=int(r.fy), share=float(r.defense_share_pct),
                         filed=r.filed_date.date(), rcept=str(r.get("dart_rcept_no", "")), qflag=r.quality_flag))
    return keep, excl30, noentry


def cap_weights(m, cap, mode="redistribute"):
    m = np.asarray(m, float); w = m / m.sum(); n = len(w)
    if cap >= 1:
        return w
    if mode == "cash":
        return np.minimum(w, cap)
    if n * cap < 1 - 1e-12:
        return np.full(n, 1.0 / n)
    capped = np.zeros(n, bool)
    for _ in range(n + 1):
        free = ~capped
        w = np.where(capped, cap, (1 - cap * capped.sum()) * m / m[free].sum())
        new = free & (w > cap + 1e-12)
        if not new.any():
            break
        capped |= new
    return w


# ------------------------------------------------------------------ 시뮬레이션
def simulate(D, sched, universe, cap, cost, cap_mode="redistribute", with_orders=False, elig_cache=None):
    s0, s1 = D.s_i, D.e_i
    n = s1 - s0 + 1
    nav = np.ones(n); gross = np.zeros(n); npos = np.zeros(n, int)
    cur, last = 1.0, s0
    orders, eps = [], []
    for ep in sched:
        if "entry_i" not in ep:
            continue
        t = ep["entry_i"]
        key = (t, universe)
        if elig_cache is not None and key in elig_cache:
            keep, excl30, noentry = elig_cache[key]
        else:
            keep, excl30, noentry = eligible(D, t, universe)
            if elig_cache is not None:
                elig_cache[key] = (keep, excl30, noentry)
        info = dict(ep, n_stocks=len(keep), excl_top30=excl30, skip_noentryprice=noentry, traded=bool(keep))
        if not keep:
            eps.append(info); continue
        nav[last - s0:t - s0] = cur
        navprev = cur
        w = cap_weights([k["mcap"] for k in keep], cap, cap_mode)
        js = np.array([k["j"] for k in keep])
        V = w * navprev / (1 + cost)
        P0 = D.pxv[t, js]
        q = V / P0
        cash = navprev - (V * (1 + cost)).sum()
        exit_i = ep["exit_i"] if ep["exit_i"] is not None else None
        exj = []
        for j in js:
            if exit_i is None:
                exj.append(None); continue
            e = exit_i
            while e <= s1 and not np.isfinite(D.pxv[e, j]):
                e += 1
            exj.append(e if e <= s1 else None)
        endd = max([e for e in exj if e is not None] + [exit_i if exit_i is not None else s1]) if any(e is not None for e in exj) else s1
        if any(e is None for e in exj):
            endd = s1
        alive = np.ones(len(js), bool)
        sells = []
        for d in range(t, endd + 1):
            val = q * D.pxff[d, js]
            for k, e in enumerate(exj):
                if alive[k] and e == d:
                    proceeds = q[k] * D.pxv[d, js[k]]
                    cash += proceeds * (1 - cost)
                    alive[k] = False
                    if with_orders:
                        sells.append(dict(event=ep["event"], code=keep[k]["code"], name=D.names[keep[k]["code"]], side="SELL",
                                           decision_date=D.td[d].date(), exec_date=D.td[d].date(), price=D.pxv[d, js[k]],
                                           qty=q[k], value=proceeds, cost=proceeds * cost,
                                           info_source=ep["exit_reason"] if d == exit_i else ep["exit_reason"] + " / 청산일 가격 없음→다음 가격일",
                                           **_sell_info(D, ep, d)))
            posv = (val * alive).sum()
            nav[d - s0] = cash + posv
            gross[d - s0] = posv / nav[d - s0]
            npos[d - s0] = alive.sum()
        if with_orders:
            buys = []
            for k in range(len(js)):
                pubs = [pd.Timestamp(keep[k]["filed"])]
                src = f"rule_p({ep['p_used']}); DART 사업보고서 FY{keep[k]['fy']} 비중 {keep[k]['share']:.0f}% (rcept {keep[k]['rcept']}); mcap·cutoff {D.td[t-1].date()}"
                if ep.get("ann_applied"):
                    pubs.append(pd.Timestamp(ep["announce"])); src += f"; 시작일 공표 {ep['announce']}"
                buys.append(dict(event=ep["event"], code=keep[k]["code"], name=D.names[keep[k]["code"]], side="BUY",
                                 decision_date=D.td[t].date(), exec_date=D.td[t].date(), price=P0[k], qty=q[k], value=V[k],
                                 cost=V[k] * cost, info_source=src, info_public_date=max(pubs).date(),
                                 info_usable_date=D.td[D.next_td(max(pubs))].date(), signal_date=D.td[t - 1].date(),
                                 weight=w[k], fy_used=keep[k]["fy"], filed_date=keep[k]["filed"]))
            orders += buys + sells
        cur = nav[endd - s0]
        last = endd + 1
        info.update(weights={keep[k]["code"]: float(w[k]) for k in range(len(js))}, cash_w=float(1 - w.sum()),
                    nav_before=navprev, nav_after=cur, end_i=endd)
        eps.append(info)
    nav[last - s0:] = cur
    ret = np.empty(n); ret[0] = nav[0] - 1; ret[1:] = nav[1:] / nav[:-1] - 1
    return dict(nav=nav, ret=ret, gross=gross, npos=npos, eps=eps, orders=orders)


def _sell_info(D, ep, d):
    if ep["exit_reason"].startswith("취소"):
        pub = pd.Timestamp(ep["cancel_announce"])
        return dict(info_public_date=pub.date(), info_usable_date=D.td[ep["can_i"]].date(), signal_date=None)
    if ep["exit_reason"].startswith("E=실제"):
        pub = pd.Timestamp(ep["announce"])
        return dict(info_public_date=pub.date(), info_usable_date=D.td[ep["ann_i"]].date(), signal_date=None)
    return dict(info_public_date=None, info_usable_date=None, signal_date=None)


# ------------------------------------------------------------------ 지표
def sharpe(r):
    s = np.std(r, ddof=1)
    return float(np.mean(r) / s * math.sqrt(252)) if s > 0 else float("nan")


def metrics(D, r, gross=None, eps=None):
    nav = np.cumprod(1 + r)
    rf = np.r_[D.cd91[D.s_i - 1] if D.s_i > 0 else D.cd91[D.s_i], D.cd91[D.s_i:D.e_i]] / 100 / 252
    ex = r - rf
    out = dict(CAGR=nav[-1] ** (252 / len(r)) - 1, Vol=np.std(r, ddof=1) * math.sqrt(252),
               Sharpe_CD91=float(np.mean(ex) / np.std(ex, ddof=1) * math.sqrt(252)), Sharpe_rf0=sharpe(r),
               MDD=float((nav / np.maximum.accumulate(nav) - 1).min()), NAV_end=nav[-1], n_days=len(r))
    if eps is not None:
        tr = [e for e in eps if e.get("traded")]
        out.update(n_events=len(tr), win_rate=float(np.mean([e["nav_after"] / e["nav_before"] > 1 for e in tr])) if tr else float("nan"))
    if gross is not None:
        out["avg_exposure"] = float(np.mean(gross))
    return out


def k200_returns(D):
    k = D.k200
    return k[D.s_i:D.e_i + 1] / k[D.s_i - 1:D.e_i] - 1


# ------------------------------------------------------------------ 단일 후보 실행(동결 대상)
def run_single(D, params, out, universe):
    os.makedirs(out, exist_ok=True)
    rules = {"봄": params["rule_spring"], "여름": params["rule_summer"]}
    sch = schedule(D, D.ev, rules, params["LEAD"], params["EXIT_OFF"], params["ANN"])
    dates = D.td[D.s_i:D.e_i + 1]
    res = {c: simulate(D, sch, universe, params["CAP"], COSTS[c], with_orders=True) for c in COSTS}
    a, b = res["50bp"], res["80bp"]
    pd.DataFrame(dict(date=dates.date, ret_50bp=a["ret"], nav_50bp=a["nav"], ret_80bp=b["ret"], nav_80bp=b["nav"],
                      gross_exposure=a["gross"], n_positions=a["npos"])).to_csv(f"{out}/daily_returns.csv", index=False)
    OCOLS = ["event", "code", "name", "side", "decision_date", "exec_date", "price", "qty", "value", "cost", "info_source",
             "info_public_date", "info_usable_date", "signal_date", "weight", "fy_used", "filed_date"]
    for c in COSTS:
        pd.DataFrame(res[c]["orders"], columns=OCOLS).to_csv(f"{out}/orders_{c}.csv", index=False)
    kr = k200_returns(D)
    rows = []
    for e in a["eps"]:
        row = dict(event=e["event"], name=e["name"], status=e["status"], p_rule=e.get("p_rule"), p_used=e.get("p_used"),
                   start=e["start"], announce=e.get("announce"), ann_applied=e.get("ann_applied"), entry=e.get("entry"),
                   exit=e.get("exit"), exit_reason=e.get("exit_reason", e.get("skip")), traded=e.get("traded", False),
                   n_stocks=e.get("n_stocks", 0), open=e.get("open"),
                   weights="; ".join(f"{D.names[c]}({c}) {w:.3f}" for c, w in e.get("weights", {}).items()),
                   cash_weight=e.get("cash_w"),
                   excluded_top30="; ".join(f"{D.names[c]}({c})" for c in e.get("excl_top30", [])))
        if e.get("traded"):
            t, ed = e["entry_i"], e["end_i"]
            e80 = [x for x in b["eps"] if x["event"] == e["event"]][0]
            row.update(pnl_50bp=e["nav_after"] / e["nav_before"] - 1, pnl_80bp=e80["nav_after"] / e80["nav_before"] - 1,
                       k200_ret=D.k200[ed] / D.k200[t] - 1)
            row["excess_50bp"] = row["pnl_50bp"] - row["k200_ret"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{out}/event_pnl.csv", index=False)
    held = np.r_[0, a["npos"][:-1]] > 0
    mrows = []
    for c in COSTS:
        m = metrics(D, res[c]["ret"], res[c]["gross"], res[c]["eps"]); m["series"] = f"strategy_{c}"; mrows.append(m)
    m = metrics(D, kr); m["series"] = "KOSPI200_buyhold"; mrows.append(m)
    m = metrics(D, np.where(held, kr, 0.0)); m["series"] = "KOSPI200_same_days"; mrows.append(m)
    pd.DataFrame(mrows).to_csv(f"{out}/metrics.csv", index=False)
    return res, sch, pd.DataFrame(mrows)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "selected_params.json"))
    ap.add_argument("--start", default="2023-01-01"); ap.add_argument("--end", default="2026-11-20")
    ap.add_argument("--manifest", default=None, help="입력 MANIFEST.json (있으면 대조)")
    a = ap.parse_args()
    P = json.load(open(a.params))
    if a.manifest:
        man = json.load(open(a.manifest))
        bad = [k for k, v in man.items() if os.path.exists(os.path.join(os.path.dirname(a.manifest), k)) and sha(os.path.join(os.path.dirname(a.manifest), k)) != v["sha256"]]
        print("MANIFEST mismatch:", bad if bad else "없음")
    D = Data(a.input, a.start, a.end)
    _, _, m = run_single(D, P["params"], a.out, P["universe"])
    print(m.to_string())
    print({f: sha(os.path.join(a.out, f)) for f in sorted(os.listdir(a.out)) if f.endswith(".csv")})
