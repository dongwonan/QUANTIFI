"""R&D 전략 월간 종목 선정 (확정 방식: 규칙 버전 공시 기준 + Louvain 20회 → 롱·숏 각 30 동일비중).

입력 (--root 아래 팀프로젝트 폴더 구조):
  rdme_pkg/                       원본 전략 코드·데이터 (rd_me_MST_전략.py, rd_me_MST_전략_중위값.py, data/)
  data_2010_20261124/             DataGuide 확장 (수정주가, 시가총액, 거래대금; ~2026-11-03)
  backtests/repro_20261201/krx_daily_20260831_20261130.csv   KRX 일별 (~2026-11-30)
  --kiwoom-dir                    kiwoom_fetch_daily.py 결과 (2026-11 이후 키움 일봉)
처리:
  주가·시총·거래대금을 패키지 → DataGuide → KRX → 키움 순으로 이어 붙임(각 접점에서 비율 보정),
  형성일 t(직전 월말)에서 공시 규칙 통과 기업만으로 군집 평균 R&D 기준선과 롱·숏 선정,
  상관행렬에 1e-12 노이즈를 준 Louvain 20회(시드 1~20)에서 많이 뽑힌 순으로 30종목.
출력: --out CSV (kiwoom_mock_entry.py가 읽는 형식). 주문은 하지 않음.
"""
import argparse, importlib.util, unicodedata, sys, json
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
from scipy.sparse.csgraph import minimum_spanning_tree
from networkx.algorithms.community import louvain_communities

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--kiwoom-dir", default=None)
ap.add_argument("--krx", default=None, help="KRX 일별 CSV (기본: <root>/backtests/repro_20261201/krx_daily_20260831_20261130.csv)")
ap.add_argument("--formation", default=None, help="YYYY-MM-DD 월말. 기본: 데이터 마지막 날의 직전 월말")
ap.add_argument("--runs", type=int, default=20)
ap.add_argument("--capital", type=float, default=1e8)
ap.add_argument("--out", required=True)
ap.add_argument("--codes-out", default=None, help="키움 조회용 종목코드 목록을 저장하고 종료")
a = ap.parse_args()

W = Path(a.root); PKG = W / "rdme_pkg"; D = PKG / "data"; EXT = W / "data_2010_20261124"
KRX = Path(a.krx) if a.krx else W / "backtests/repro_20261201/krx_daily_20260831_20261130.csv"
path = next(f for f in PKG.glob("rd_me_MST_*.py") if "중위값" in unicodedata.normalize("NFC", f.name))
spec = importlib.util.spec_from_file_location("adapter", path); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
s = A.s
codes = pd.read_csv(D / "universe_codes.csv", dtype=str); C2N = dict(zip(codes.code6, codes.name)); N2C = dict(zip(codes.name, codes.code6))

# ---------- market data: package -> DataGuide ext -> KRX -> Kiwoom ----------
def load_market():
    L = A.load_data_local()
    rd = lambda f: pd.read_csv(EXT / f, index_col=0, parse_dates=True).rename(columns=C2N)
    px_ext = rd("수정주가(현금배당포함).csv"); me_ext = rd("시가총액(백만원)(일간, 1999~).csv"); dv_ext = rd("코스피코스닥_거래대금.csv")
    k = pd.read_csv(KRX, dtype={"code": str, "date": str}); k["date"] = pd.to_datetime(k.date); k["nm"] = k.code.map(C2N); k = k.dropna(subset=["nm"])
    for c in ["close", "mktcap", "trdval"]: k[c] = pd.to_numeric(k[c].astype(str).str.replace(",", ""), errors="coerce")
    kc = k.pivot_table(index="date", columns="nm", values="close", aggfunc="last")
    km = k.pivot_table(index="date", columns="nm", values="mktcap", aggfunc="last") / 1e6
    kv = k.pivot_table(index="date", columns="nm", values="trdval", aggfunc="last")
    cols = L["px_daily"].columns; E1 = pd.Timestamp("2026-11-03"); E2 = kc.index.max()
    px = L["px_daily"]; last = px.index.max()
    ext = px_ext.reindex(columns=cols).loc[(px_ext.index > last) & (px_ext.index <= E1)]
    kpx = kc.reindex(columns=cols).loc[kc.index > E1] * (px_ext.reindex(columns=cols).loc[E1] / kc.reindex(columns=cols).loc[E1])
    px = pd.concat([px, ext, kpx]).sort_index()
    me_d = s.read_wide(D / "시가총액.csv"); lm = me_d.index.max()
    me_d = pd.concat([me_d, me_ext.reindex(columns=me_d.columns).loc[(me_ext.index > lm) & (me_ext.index <= E1)],
                      km.reindex(columns=me_d.columns).loc[km.index > E1]]).sort_index()
    dv = pd.concat([dv_ext.loc[dv_ext.index <= E1], kv.loc[kv.index > E1]]).sort_index(); dv = dv.loc[:, ~dv.columns.duplicated()]
    if a.kiwoom_dir:   # Kiwoom daily after the KRX file; scale prices and market cap at the last KRX day
        parts = sorted(Path(a.kiwoom_dir).glob("part_*.csv"))
        kw = pd.concat([pd.read_csv(p, dtype={"code": str, "date": str}) for p in parts]); kw["date"] = pd.to_datetime(kw.date); kw["nm"] = kw.code.map(C2N)
        kw = kw.dropna(subset=["nm"]).drop_duplicates(["date", "nm"])
        wc = kw.pivot(index="date", columns="nm", values="close").astype(float); wv = kw.pivot(index="date", columns="nm", values="trdval_mil").astype(float) * 1e6
        base_px = px.reindex(columns=wc.columns).loc[:E2].ffill().iloc[-1]; base_k = wc.loc[:E2].ffill().iloc[-1]
        new = wc.loc[wc.index > E2]
        px = pd.concat([px, (new * (base_px / base_k)).reindex(columns=px.columns)]).sort_index()
        base_me = me_d.reindex(columns=wc.columns).loc[:E2].ffill().iloc[-1]
        me_d = pd.concat([me_d, (new * (base_me / base_k)).reindex(columns=me_d.columns)]).sort_index()
        dv = pd.concat([dv, wv.loc[wv.index > E2].reindex(columns=dv.columns)]).sort_index()
        print(f"[키움] {len(parts)}개 파일, {wc.shape[1]}종목, {new.index.min().date() if len(new) else '-'}~{new.index.max().date() if len(new) else '-'}", flush=True)
    adv_new = dv.rolling(20, min_periods=15).mean().resample("ME").last()
    adv = L["adv"]; adv = pd.concat([adv.loc[adv.index <= pd.Timestamp("2026-08-31")], adv_new.reindex(columns=adv.columns).loc[adv_new.index > pd.Timestamp("2026-08-31")]])
    px_old = s.read_wide(D / "수정주가_월간_2010_2015.csv")
    px_m = px.resample("ME").last().combine_first(px_old.resample("ME").last()).sort_index()
    return dict(px_daily=px, px_m=px_m, me=me_d.resample("ME").last(), adv=adv), px.index.max()

# ---------- R&D (original 25% screen) with receipt-date and fiscal-year panels ----------
PUB = FYP = None
def load_rnd(me_index):
    global PUB, FYP
    rn = pd.read_parquet(D / "rnd_merged.parquet")
    fs = pd.read_csv(D / "매출액.csv", dtype=str, low_memory=False); fs["code6"] = fs["코드"].str[1:]
    sales = fs.set_index("code6").iloc[:, 6:-1]; sales = sales.loc[~sales.index.duplicated()].T
    sales.index = pd.to_datetime(sales.index, errors="coerce"); sales = sales[sales.index.notna()]
    sales = sales.apply(lambda c: pd.to_numeric(c.astype(str).str.replace(",", ""), errors="coerce")) * 1000
    sy = sales.resample("YE").last(); sy.index = sy.index.year
    rn["sales"] = [sy.at[f, t] if f in sy.index and t in sy else np.nan for t, f in zip(rn.ticker, rn.fy)]
    dev = (rn.rnd_won / rn.sales * 100 / rn.ratio - 1).abs(); rn = rn[(dev <= .25) | dev.isna()]
    rn = rn[rn.rnd_won.notna() & rn.rcept_dt.notna()].drop_duplicates(["ticker", "fy"]).copy()
    rn["nm"] = rn.ticker.map(C2N).fillna(rn.name.str.replace(r"^\(주\)|\(주\)$", "", regex=True))
    rn["rcept_dt"] = pd.to_datetime(rn.rcept_dt); rn["avail"] = rn.rcept_dt + pd.offsets.MonthEnd(1)
    rn = rn.sort_values(["nm", "avail", "fy"])
    grid = pd.date_range(min(rn.avail.min(), me_index.min()), me_index.max(), freq="ME")
    piv = lambda v: rn.pivot_table(index="avail", columns="nm", values=v, aggfunc="last").resample("ME").last().reindex(grid).ffill().reindex(me_index)
    PUB = piv("rcept_dt"); FYP = piv("fy")
    return piv("rnd_won")

mk, last_day = load_market()
s.load_data = lambda: mk; s.load_rnd = load_rnd
# formation = last month-end before today (or --formation); data after it is ignored for the signal
t = pd.Timestamp(a.formation) if a.formation else (pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1))
s.T1 = t
P = s.build_panels(); held = s.make_held_map(P)
assert t in P["me"].index, f"형성일 {t.date()}가 데이터에 없습니다"
if a.codes_out:
    pd.DataFrame({"name": P["cols"], "code": [N2C.get(c) for c in P["cols"]]}).dropna().to_csv(a.codes_out, index=False, encoding="utf-8-sig")
    print("codes", len(P["cols"])); sys.exit()
print(f"[형성일] {t.date()}  (데이터 마지막 날 {last_day.date()})", flush=True)

pub = PUB.reindex(columns=P["cols"]).loc[t]; fy = FYP.reindex(columns=P["cols"]).loc[t]
fresh = fy.ge(t.year - 1 if t.month >= 5 else t.year - 2) & pub.le(t)

# ---------- one-date Louvain clusters with tiny correlation noise ----------
lp = np.log(P["px_daily"].where(P["px_daily"] > 0)).diff(); weekly = lp.resample("W-FRI").sum(min_count=3)
tv = P["adv"].loc[t].dropna(); liquid = tv[tv > tv.quantile(s.LIQ_CUT)].index
cand = [c for c in P["cols"] if held[t].get(c, False) and c in liquid and c in lp.columns and pd.notna(P["mom"].at[t, c])]
win = weekly.loc[:t, cand].tail(s.TREE_WIN); ok = [c for c in cand if win[c].notna().sum() >= int(s.TREE_WIN * .77)]
corr0 = np.nan_to_num(np.corrcoef(s.beta_residual(win[ok]).values.T))
def labels_for(seed):
    e = np.random.default_rng(seed).normal(0, 1e-12, corr0.shape); corr = corr0 * (1 + (e + e.T) / 2)
    dist = np.sqrt(np.clip(2 * (1 - corr), 1e-9, None)); np.fill_diagonal(dist, 0)
    mst = minimum_spanning_tree(dist).toarray(); G = nx.Graph()
    for i, j in np.argwhere(mst > 0): G.add_edge(ok[i], ok[j], weight=float(1 - dist[i, j] ** 2 / 2) + 1.0)
    return pd.Series({n: k for k, cset in enumerate(louvain_communities(G, weight="weight", seed=s.SEED)) for n in cset}).reindex(ok)

rd = P["rd_me"].loc[t]
pool = rd[held[t].fillna(False) & rd.index.isin(liquid) & rd.notna() & np.isfinite(rd) & (rd > 0)]
n = s.N_LEG; cntL = {}; cntS = {}
for seed in range(1, a.runs + 1):
    lab = labels_for(seed).dropna(); mom = P["mom"].loc[t, lab.index].astype(float)
    sig = (s.W_OWN * mom.rank(pct=True) + s.W_GRP * mom.groupby(lab).transform("mean").rank(pct=True)) / (s.W_OWN + s.W_GRP)
    weak = (sig.reindex(pool.index) <= sig.reindex(pool.index).quantile(s.SHORT_SCR)).fillna(False)
    pl = lab.reindex(pool.index); pp = pool[pl.notna()]; pl = pl.dropna()
    amt = P["rnd"].loc[t].reindex(pp.index); fr = fresh.reindex(pp.index).fillna(False)
    cut = amt.where(fr).groupby(pl).transform("mean")
    Lc = pp[(amt > cut).fillna(False) & fr]; Sc = pp[weak.reindex(pp.index).fillna(False) & (amt < cut).fillna(False) & fr]
    ln = Lc.nlargest(n).index; sn = Sc.drop(index=ln, errors="ignore").nsmallest(n).index
    for k in ln: cntL[k] = cntL.get(k, 0) + 1
    for k in sn: cntS[k] = cntS.get(k, 0) + 1

def pick(cnt, asc):
    d = pd.DataFrame({"f": pd.Series(cnt), "r": pool.reindex(list(cnt))})
    return d.sort_values(["f", "r"], ascending=[False, asc]).head(n)
L = pick(cntL, False); S = pick(cntS, True)
close = P["px_daily"].loc[:t].ffill().iloc[-1]
rows = []
for side, D_ in [("롱", L), ("숏", S)]:
    for i, (nm, r) in enumerate(D_.iterrows(), 1):
        px = float(close.get(nm, np.nan)); q = np.floor(a.capital / n / px) if px > 0 else 0
        rows.append({"방향": side, "순위": i, "종목": nm, "코드": N2C.get(nm), "20회중선정": int(r.f), "레그내비중": 1 / n,
                     "R&D/시총": float(r.r), "R&D(원)": float(P["rnd"].at[t, nm]), "시가총액(원)": float(P["me"].at[t, nm] * 1e6),
                     "R&D회계연도": int(fy[nm]), "공시접수일": str(pd.Timestamp(pub[nm]).date()), "모멘텀(t-2/t-13)": float(P["mom"].at[t, nm]),
                     "형성일종가": px, "수량(1억기준)": q, "금액(원)": q * px})
out = pd.DataFrame(rows); out.to_csv(a.out, index=False, encoding="utf-8-sig")
print(f"[선정] 롱 {len(L)} / 숏 {len(S)} → {a.out}")
print(f"  롱 20회 모두 선정 {int((L.f == a.runs).sum())}종목, 숏 {int((S.f == a.runs).sum())}종목 / 후보 풀 {len(pool)}, 군집 대상 {len(ok)}, 공시 통과 {int(fresh.reindex(pool.index).fillna(False).sum())}")
