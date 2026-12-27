from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

LEAD = (5, 10, 15, 20, 25, 30)
EXIT_K = (1, 2, 3)
REACT_WIN = (1, 2, 3, 5)
REACT_TH = (0, .025, .05, .075, .1)
EARLY = (None, .7, .5, .3, .2, .1)
RETAIL = (None, 10, 20, 40)
REACTIONS = (None,) + tuple((w, th) for w in REACT_WIN for th in REACT_TH)
HIST_YEARS = 3
METHOD = "wmean"
IS_START = "2010-01-04"
IS_END = "2022-12-31"
OOS_START = "2023-01-02"
OOS_END = "2026-11-20"
SENTINEL = 1000000000


def read_series(folder, name, column):
    return pd.read_csv(folder / name, index_col="date", parse_dates=True)[column].sort_index()


class Data:
    def __init__(self, folder, start, end):
        self.folder = Path(folder)
        self.start = pd.Timestamp(start)
        self.end = pd.Timestamp(end)
        cal = read_series(self.folder, "calendar.csv", "trading_day")
        k200 = read_series(self.folder, "kospi200.csv", "kospi200_close")
        cal = cal.index[cal.eq(1)]
        self.dates = cal.union(k200.index[k200.index < cal.min()])
        self.dates = self.dates[self.dates <= self.end]
        self.first = self.dates.searchsorted(self.start)
        self.last = len(self.dates) - 1
        self.quarters = self.dates.to_period("Q")
        self.qstarts = {
            quarter: int(self.dates.searchsorted(self.dates[self.quarters == quarter][0]))
            for quarter in self.quarters.unique()
        }
        self.events = self.read_events()
        self.plans = self.make_plans()

    def read_events(self):
        dart = pd.read_csv(self.folder / "dart_I002_2005.csv", dtype=str)
        public = pd.to_datetime(dart.rcept_dt, format="%Y%m%d")
        title = dart.report_nm.str.replace(r"\s+", "", regex=True)
        standalone = "영업(잠정)실적(공정공시)"
        consolidated = "연결재무제표기준" + standalone
        valid = (
            title.isin([consolidated, standalone])
            & dart.stock_code.str.fullmatch(r"[0-9]{6}", na=False)
            & public.le(self.end)
        )
        events = dart.loc[valid, ["stock_code", "corp_name", "rcept_no", "source_url"]].copy()
        events["public"] = public[valid]
        events["quarter"] = events.public.dt.to_period("Q")
        events["standalone"] = title[valid].eq(standalone)
        events = events.sort_values(["public", "standalone", "rcept_no"])
        events = events.drop_duplicates(["stock_code", "quarter"]).reset_index(drop=True)
        kind = pd.read_csv(self.folder / "kind_release_time.csv", dtype=str)
        events = events.merge(
            kind[["rcept_no", "kind_disclosed_at_kst", "kind_match_method"]],
            on="rcept_no", how="left", validate="one_to_one",
        )
        timestamp = pd.to_datetime(events.kind_disclosed_at_kst, format="ISO8601", utc=True)
        timestamp = timestamp.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
        events["timestamp"] = timestamp.where(timestamp.dt.normalize().eq(events.public))
        minutes = events.timestamp.dt.hour * 60 + events.timestamp.dt.minute
        cutoff = np.where(events.public.lt("2016-08-01"), 14 * 60 + 50, 15 * 60 + 20)
        on_calendar = events.public.isin(self.dates)
        known_same_day = on_calendar & minutes.lt(cutoff)
        # 2016년 8월 이후 정규장 시작은 그대로이며, IS 과거 개장 시각도 09:00으로 분류한다.
        events["timing"] = np.select(
            [~on_calendar, known_same_day & minutes.lt(540), known_same_day],
            ["nontrading", "before_open", "intraday"], default="after_close",
        )
        events["reaction"] = np.where(
            known_same_day, self.dates.searchsorted(events.public),
            self.dates.searchsorted(events.public, side="right"),
        )
        events.loc[events.public.lt(self.dates[0]), "reaction"] = -1
        events.loc[events.reaction.gt(self.last), "reaction"] = SENTINEL
        events["offset"] = events.reaction - events.quarter.map(self.qstarts)
        return events

    def make_plans(self):
        plans = []
        quarterly = {
            quarter: history.set_index("stock_code")
            for quarter, history in self.events.groupby("quarter")
        }
        for quarter, qstart in self.qstarts.items():
            kn = qstart - 40
            if kn < 0 or quarter < self.start.to_period("Q") or kn > self.last:
                continue
            past = [quarterly.get(quarter - 4 * lag) for lag in (1, 2, 3)]
            if any(history is None for history in past):
                continue
            history = pd.concat(
                [h.loc[h.reaction.between(0, kn), "offset"] for h in past],
                axis=1, join="inner",
            ).dropna()
            if history.empty:
                continue
            offsets = np.floor(np.average(history, axis=1, weights=np.exp(-np.arange(1, 4) / 2)) + .5)
            d = qstart + offsets.astype(int)
            plan = pd.DataFrame({"stock_code": history.index, "d": d, "kn": kn, "quarter": quarter})
            plan["early_pct"] = plan.d.rank(method="average", pct=True)
            if quarter in quarterly:
                plan["actual_r"] = plan.stock_code.map(quarterly[quarter].reaction)
                plan["actual_event"] = plan.stock_code.map(
                    pd.Series(quarterly[quarter].rcept_no, index=quarterly[quarter].index)
                )
            else:
                plan["actual_r"] = np.nan
                plan["actual_event"] = None
            plans.append(plan)
        result = pd.concat(plans, ignore_index=True) if plans else pd.DataFrame(
            columns=["stock_code", "d", "kn", "quarter", "early_pct", "actual_r", "actual_event"]
        )
        result["actual_r"] = result.actual_r.fillna(SENTINEL).astype(int)
        return result

    def date_check(self):
        def summarize(plans):
            error = plans.loc[plans.actual_r.le(self.last), "d"] - plans.loc[plans.actual_r.le(self.last), "actual_r"]
            return {
                "plans": len(plans), "linked": len(error),
                "mae": float(error.abs().mean()) if len(error) else None,
                "hit_within_2": float(error.abs().le(2).mean()) if len(error) else None,
                "mean_signed_error": float(error.mean()) if len(error) else None,
            }

        return {
            "method": METHOD, "hist_years": HIST_YEARS, **summarize(self.plans),
            "quarterly": {str(q): summarize(p) for q, p in self.plans.groupby("quarter")},
        }

    def load_market(self, cutoff=None):
        market_end = self.end if cutoff is None else pd.Timestamp(cutoff)
        self.last = self.dates.searchsorted(market_end, side="right") - 1
        market_dates = self.dates[:self.last + 1]
        self.events = self.events[self.events.public.le(market_end)].copy()
        self.events.loc[self.events.reaction.gt(self.last), "reaction"] = SENTINEL
        self.plans = self.make_plans()
        self.codes = pd.Index(sorted(set(self.plans.stock_code)))
        self.names = pd.read_csv(self.folder / "code_name_current.csv", dtype=str).drop_duplicates("code").set_index("code")["name"]
        self.events_by_receipt = self.events.set_index("rcept_no")
        self.plans["stock"] = self.codes.get_indexer(self.plans.stock_code)
        self.k200 = read_series(self.folder, "kospi200.csv", "kospi200_close").reindex(market_dates).to_numpy()
        cd = read_series(self.folder, "cd91.csv", "cd91_annual_pct")
        self.cd = cd.reindex(cd.index.union(market_dates)).sort_index().ffill().reindex(market_dates).shift().to_numpy() / 25200
        self.cutoff = read_series(self.folder, "top30_cutoff.csv", "cutoff_mcap_mil").reindex(market_dates).to_numpy()

        def load(name):
            import pyarrow.parquet as pq

            path = self.folder / name
            columns = self.codes.intersection(pq.ParquetFile(path).schema.names).tolist()
            frame = pd.read_parquet(path, columns=columns)
            return np.ascontiguousarray(
                frame.reindex(index=market_dates, columns=self.codes).to_numpy(dtype=np.float64)
            )

        self.price = load("price_tr.parquet").copy()
        self.price[~np.isfinite(self.price) | (self.price <= 0)] = np.nan
        self.mcap = load("mcap.parquet")
        tv = load("tv.parquet")
        retail = load("retail.parquet")
        self.retail = make_retail(tv, retail)
        self.marks = pd.DataFrame(self.price).ffill().to_numpy()
        self.next_valid = next_valid_prices(self.price)
        self.history = []
        used = self.events[self.events.stock_code.isin(self.codes) & self.events.reaction.between(1, self.last)]
        for stock_code, group in used.groupby("stock_code"):
            stock = self.codes.get_loc(stock_code)
            starts = group.reaction.to_numpy(dtype=int) - 1
            values = []
            for w in REACT_WIN:
                ends = starts + w
                inside = ends <= self.last
                p0 = self.price[starts[inside], stock]
                p1 = self.price[ends[inside], stock]
                reaction = p1 / p0 - self.k200[ends[inside]] / self.k200[starts[inside]]
                valid = np.isfinite(reaction)
                values.append((ends[inside][valid], reaction[valid], group.quarter.array.asi8[inside][valid]))
            self.history.append((stock, values))
        self.plans["d_quarter"] = self.quarters[np.minimum(self.plans.d.to_numpy(dtype=int), len(self.dates) - 1)]
        source_quarters = self.plans.quarter.array.asi8
        self.plans["kn_budget"] = self.plans.d_quarter.map(self.qstarts).astype(int) - 40
        self.plans["kn_budget"] = np.maximum(self.plans.kn_budget, self.plans.kn)
        lower_dates = self.dates[:self.last + 1] - pd.DateOffset(years=1)
        self.lower = self.dates.searchsorted(lower_dates)
        self.score_kn = self.reaction_scores(self.plans.kn_budget.to_numpy(), source_quarters)
        self.cache = {}
        self.score_cache = {}
        self.quarter_codes, self.budget_quarters = pd.factorize(self.plans.d_quarter, sort=True)

    def reaction_scores(self, days, quarters):
        scores = np.full((len(days), len(REACT_WIN)), -np.inf)
        positions_by_stock = self.plans.groupby("stock").indices
        for stock, values in self.history:
            for row in positions_by_stock[stock]:
                day = days[row]
                if not 0 <= day <= self.last:
                    continue
                for col, (ends, reactions, published_quarters) in enumerate(values):
                    usable = (ends >= self.lower[day]) & (ends <= day) & (published_quarters != quarters[row])
                    if usable.any():
                        scores[row, col] = reactions[usable].max()
        return scores

    def trades(self, lead, exit_k):
        key = (lead, exit_k)
        if key not in self.cache:
            plans = self.plans
            stock = plans.stock.to_numpy(dtype=int)
            en = plans.d.to_numpy(dtype=int) - lead
            si = en - 1
            scheduled = plans.d.to_numpy(dtype=int) - exit_k
            kn = plans.kn.to_numpy(dtype=int)
            budget_kn = plans.kn_budget.to_numpy(dtype=int)
            actual = plans.actual_r.to_numpy(dtype=int)
            valid_time = (en >= self.dates.searchsorted(IS_START)) & (si > kn) & (en < scheduled)
            eligibility = (
                valid_time & (en >= self.first) & (en <= self.last) & (actual > en)
                & self.in_market(si, stock, check_price=True)
            )
            entries = np.flatnonzero(eligibility)
            entries = entries[np.isfinite(self.price[en[entries], stock[entries]])]
            entries = entries[np.argsort(en[entries], kind="stable")]
            due = np.minimum(scheduled[entries], actual[entries])
            exits = np.full(len(entries), SENTINEL)
            inside = due <= self.last
            exits[inside] = self.next_valid[due[inside], stock[entries[inside]]]
            if lead not in self.score_cache:
                self.score_cache[lead] = self.reaction_scores(si, plans.quarter.array.asi8)
            score_si = self.score_cache[lead]
            budget = valid_time & (si > budget_kn) & self.in_market(budget_kn, stock)
            self.cache[key] = (entries, en, si, due, exits, score_si, budget, scheduled)
        return self.cache[key]

    def in_market(self, days, stock, check_price=False):
        inside = (days >= 0) & (days <= self.last)
        result = np.zeros(len(days), dtype=bool)
        asof = days[inside]
        result[inside] = self.mcap[asof, stock[inside]] >= self.cutoff[asof]
        if check_price:
            result[inside] &= np.isfinite(self.price[asof, stock[inside]])
        return result

    def candidate(self, key, scheme):
        lead, exit_k, r, e, p = key
        entries, en, si, due, exits, score_si, budget, scheduled = self.trades(lead, exit_k)
        plans = self.plans
        quarter_codes, quarters = self.quarter_codes, self.budget_quarters
        mask = np.ones(len(plans), dtype=bool)
        if e:
            mask &= plans.early_pct.to_numpy() <= EARLY[e]
        if scheme == "B":
            included = budget & mask
            if r:
                w, th = REACTIONS[r]
                included &= self.score_kn[:, REACT_WIN.index(w)] >= th
            budgets = np.bincount(quarter_codes[included], minlength=len(quarters))
            n = budgets[quarter_codes[entries]]
            mask[entries] &= (n > 0) & (si[entries] > plans.kn_budget.to_numpy()[entries])
        else:
            n = np.full(len(entries), 10)
            budgets = None
        if r:
            w, th = REACTIONS[r]
            mask &= score_si[:, REACT_WIN.index(w)] >= th
        if p:
            stocks = plans.stock.to_numpy()[entries]
            mask[entries] &= self.retail[p - 1, si[entries], stocks] > 0
        keep = mask[entries]
        ids = entries[keep]
        return (
            ids, en[ids], exits[keep], plans.stock.to_numpy(dtype=int)[ids],
            n[keep].astype(float), due[keep], scheduled[ids], budgets, quarters,
        )


@njit
def next_valid_prices(price):
    result = np.empty(price.shape, dtype=np.int32)
    for stock in range(price.shape[1]):
        next_day = SENTINEL
        for day in range(price.shape[0] - 1, -1, -1):
            if np.isfinite(price[day, stock]):
                next_day = day
            result[day, stock] = next_day
    return result


@njit
def make_retail(tv, retail):
    result = np.full((3, tv.shape[0], tv.shape[1]), np.nan)
    for w, n in enumerate((10, 20, 40)):
        for stock in range(tv.shape[1]):
            count = 0
            flow = 0.
            value = 0.
            for day in range(tv.shape[0]):
                if np.isfinite(tv[day, stock]) and tv[day, stock] >= 0 and np.isfinite(retail[day, stock]):
                    count += 1
                    flow += retail[day, stock]
                    value += tv[day, stock]
                old = day - n
                if old >= 0 and np.isfinite(tv[old, stock]) and tv[old, stock] >= 0 and np.isfinite(retail[old, stock]):
                    count -= 1
                    flow -= retail[old, stock]
                    value -= tv[old, stock]
                if day >= n - 1 and count * 4 >= n * 3 and value > 0:
                    result[w, day, stock] = flow * 1e4 / value
    return result


@njit
def simulate(price, marks, first, last, en, ex, stock, denominator, fee, reference_cash_share):
    n = len(en)
    nav = np.ones(last - first + 1)
    exposure = np.zeros(len(nav))
    count = np.zeros(len(nav), dtype=np.int32)
    cash_share = np.zeros(len(nav))
    qty = np.zeros(n)
    allocation = np.zeros(n)
    target = np.zeros(n)
    # 당일 청산대금이 반영되기 전의 현금만 신규 주문에 사용한다.
    active = np.empty(n, dtype=np.int32)
    active_n = 0
    pointer = 0
    cash = 1.
    prev_nav = 1.
    for day in range(first, last + 1):
        index = day - first
        old_cash = cash
        j = pointer
        targets = 0.
        while j < n and en[j] == day:
            target[j] = prev_nav / denominator[j]
            targets += target[j]
            j += 1
        if targets > 0. and old_cash > 1e-14 * prev_nav:
            # 수수료까지 포함한 현금 소요액으로 공통 축소 비율을 정한다.
            available = old_cash
            if len(reference_cash_share):
                available *= reference_cash_share[index]
            scale = min(1., available / (targets * (1. + fee)))
            cash_share[index] = min(1., targets * scale * (1. + fee) / old_cash)
        else:
            scale = 0.
        retained = 0
        value = 0.
        for a in range(active_n):
            trade = active[a]
            if ex[trade] == day:
                cash += qty[trade] * price[day, stock[trade]] * (1. - fee)
            else:
                value += qty[trade] * marks[day, stock[trade]]
                active[retained] = trade
                retained += 1
        for trade in range(pointer, j):
            money = target[trade] * scale
            allocation[trade] = scale
            if money > 0.:
                qty[trade] = money / price[day, stock[trade]]
                value += money
                cash -= money * (1. + fee)
                active[retained] = trade
                retained += 1
        active_n = retained
        pointer = j
        prev_nav = cash + value
        nav[index] = prev_nav
        exposure[index] = value / prev_nav
        count[index] = active_n
    return nav, exposure, count, qty, allocation, target, cash_share


def evaluate(data, candidate, fee, reference_cash_share=None):
    _, en, ex, stock, denominator, *_ = candidate
    if reference_cash_share is None:
        reference_cash_share = np.empty(0)
    return simulate(data.price, data.marks, data.first, data.last, en, ex, stock, denominator, fee, reference_cash_share)


def returns(nav):
    return nav / np.r_[1., nav[:-1]] - 1.
