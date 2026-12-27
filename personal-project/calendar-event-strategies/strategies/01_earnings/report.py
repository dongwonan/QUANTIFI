import json

import numpy as np
import pandas as pd

from engine import EARLY, REACTIONS, RETAIL, SENTINEL, evaluate, returns


def label(key):
    lead, exit_k, r, e, p = key
    score = f"{REACTIONS[r][0]}일·{REACTIONS[r][1]:.1%}" if r else "끔"
    early = f"{EARLY[e]:.0%}" if e else "끔"
    retail = f"{RETAIL[p]}일" if p else "끔"
    return f"진입 {lead}일 전 / 청산 {exit_k}일 전 / R {score} / E {early} / P {retail}"


def performance(nav, ret, cd):
    vol = np.std(ret, ddof=1)
    excess = (ret - cd)[np.isfinite(cd)]
    excess_vol = np.std(excess, ddof=1) if len(excess) > 1 else 0.
    return {
        "CAGR": nav[-1] ** (252 / len(nav)) - 1,
        "Vol": vol * np.sqrt(252),
        "Sharpe_rf0": ret.mean() / vol * np.sqrt(252) if vol > 0 else 0.,
        "Sharpe_CD91": excess.mean() / excess_vol * np.sqrt(252) if excess_vol > 0 else None,
        "MDD": np.min(nav / np.maximum.accumulate(np.r_[1., nav])[1:] - 1.),
        "NAV_end": nav[-1],
    }


def ledgers(data, candidate, result, key, fee):
    ids, en, ex, stocks, denominator, due, scheduled, *_ = candidate
    nav, _, _, quantity, allocation, target, _ = result
    orders, events = [], []
    for j in np.flatnonzero(quantity > 0):
        plan = data.plans.iloc[ids[j]]
        stock = stocks[j]
        code = data.codes[stock]
        buy = en[j]
        sell = ex[j]
        pending = sell > data.last
        mark_at = data.last if pending else sell
        entry_price = data.price[buy, stock]
        exit_price = data.marks[mark_at, stock]
        gross_in = quantity[j] * entry_price
        prior_nav = nav[buy - data.first - 1] if buy > data.first else 1.
        gross_out = quantity[j] * exit_price
        net_in = gross_in * (1 + fee)
        net_out = gross_out * (1 if pending else 1 - fee)
        dates = data.dates
        date = lambda i: dates[i].date().isoformat() if 0 <= i < len(dates) else None
        budget_kn = plan.kn_budget if candidate[-2] is not None else plan.kn
        base = {
            "event_id": f"{plan.quarter}:{code}", "stock_code": code,
            "name": data.names.get(code, code), "quantity": quantity[j],
            "source_quarter": str(plan.quarter), "budget_quarter": str(plan.d_quarter),
            "expected_reaction_date": date(plan.d), "plan_known_date": date(plan.kn),
            "budget_known_date": date(budget_kn), "signal_date": date(buy - 1),
        }
        orders.append({
            **base, "direction": "BUY", "decision_date": date(buy), "fill_date": date(buy),
            "price": entry_price, "notional": gross_in, "cost": gross_in * fee,
            "info_source": "DART/KIND 이력, 수정주가, 시가총액, 상위 30% 기준, 선택 신호",
            "info_public_date": date(buy - 1), "info_usable_date": date(buy - 1),
            "disclosure_timestamp_kst": None, "notification_receipt": None,
            "delayed_exit": False, "target": target[j], "allocation": allocation[j],
        })
        if not pending:
            early_exit = due[j] < scheduled[j]
            info = data.events_by_receipt.loc[plan.actual_event] if early_exit else None
            orders.append({
                **base, "direction": "SELL", "decision_date": date(due[j]), "fill_date": date(sell),
                "price": exit_price, "notional": gross_out, "cost": gross_out * fee,
                "info_source": info.source_url if early_exit else "예상 발표일 기반 계획 청산",
                "info_public_date": info.public.date().isoformat() if early_exit else date(plan.kn),
                "info_usable_date": date(due[j]) if early_exit else date(plan.kn),
                "disclosure_timestamp_kst": str(info.timestamp) if early_exit and pd.notna(info.timestamp) else None,
                "notification_receipt": plan.actual_event if early_exit else None,
                "delayed_exit": sell > due[j], "target": None, "allocation": None,
            })
        benchmark = data.k200[mark_at] / data.k200[buy] - 1
        events.append({
            **base, "cost_bp": round(fee * 20000), "entry_date": date(buy),
            "scheduled_exit_date": date(scheduled[j]), "due_date": date(due[j]),
            "exit_date": None if pending else date(sell), "mark_date": date(mark_at),
            "n_stocks": 1, "pnl_nav": net_out - net_in, "net_return": net_out / net_in - 1,
            "k200_return": benchmark, "excess_k200": net_out / net_in - 1 - benchmark,
            "unclosed": pending, "target_denominator": denominator[j],
            "allocation": allocation[j], "entry_notional": gross_in,
            "weight_of_previous_nav": gross_in / prior_nav,
        })
    order_frame = pd.DataFrame(orders)
    if len(order_frame):
        order_frame = order_frame.sort_values(["fill_date", "direction", "event_id"], ignore_index=True)
    return order_frame, pd.DataFrame(events)


def ledger_audit(data, orders, daily, fee):
    dates = data.dates[data.first:data.last + 1]
    cash, previous_nav = 1., 1.
    positions = {}
    nav = []
    max_cash_excess = 0.
    by_day = {day: group for day, group in orders.groupby("fill_date")} if len(orders) else {}
    assert len(orders) == 0 or (orders.info_public_date <= orders.info_usable_date).all()
    assert len(orders) == 0 or (orders.info_usable_date <= orders.decision_date).all()
    assert len(orders) == 0 or (orders.decision_date <= orders.fill_date).all()
    assert len(orders) == 0 or (
        orders.loc[orders.direction.eq("BUY"), "signal_date"]
        < orders.loc[orders.direction.eq("BUY"), "decision_date"]
    ).all()
    assert len(orders) == 0 or np.allclose(orders.cost, orders.notional * fee, rtol=0, atol=1e-13)
    for i, day in enumerate(dates, data.first):
        group = by_day.get(day.date().isoformat())
        if group is not None:
            buy = group[group.direction == "BUY"]
            max_cash_excess = max(max_cash_excess, float((buy.notional + buy.cost).sum()) - cash)
            if len(buy):
                assert np.all(buy.target <= previous_nav + 1e-12)
            for row in group.itertuples(index=False):
                stock = data.codes.get_loc(row.stock_code)
                assert abs(row.quantity * row.price - row.notional) < 1e-12
                assert np.isclose(row.price, data.price[i, stock], rtol=0, atol=1e-12)
                if row.direction == "BUY":
                    assert row.event_id not in positions
                    positions[row.event_id] = (row.quantity, stock)
                    cash -= row.notional + row.cost
                else:
                    assert positions.pop(row.event_id) == (row.quantity, stock)
                    cash += row.notional - row.cost
        previous_nav = cash + sum(qty * data.marks[i, stock] for qty, stock in positions.values())
        nav.append(previous_nav)
    nav = np.array(nav)
    error = np.max(np.abs(nav - daily))
    assert max_cash_excess < 1e-10
    assert error < 1e-10
    return {"orders": len(orders), "date_checks_passed": True, "max_nav_error": float(error),
            "max_return_error": float(np.max(np.abs(returns(nav) - returns(daily)))),
            "max_cash_overrun": max_cash_excess}


def report(data, key, scheme, folder):
    folder.mkdir(parents=True, exist_ok=True)
    candidate = data.candidate(tuple(key), scheme)
    dates = data.dates[data.first:data.last + 1]
    close = data.k200[data.first:data.last + 1]
    assert np.all(np.isfinite(close)) and np.all(close > 0), "비교지수 종가 누락"
    index_ret = close / np.r_[close[0], close[:-1]] - 1.
    cd = data.cd[data.first:data.last + 1]
    daily = pd.DataFrame({
        "date": dates, "k200_ret_buy_hold": index_ret, "k200_nav_buy_hold": np.cumprod(1 + index_ret),
    })
    metrics = [{"series": "KOSPI200 상시", "cost_bp": None,
                **performance(daily.k200_nav_buy_hold.to_numpy(), index_ret, cd)}]
    all_events = []
    all_orders = {}
    audit = {}
    reference = None
    for cost in (50, 80):
        fee = cost / 20000
        result = evaluate(data, candidate, fee, reference)
        if cost == 50:
            reference = result[-1]
        nav, exposure, positions, *_ = result
        ret = returns(nav)
        active = np.r_[False, positions[:-1] > 0]
        matched = index_ret * active
        suffix = f"{cost}bp"
        daily[f"ret_{suffix}"] = ret
        daily[f"nav_{suffix}"] = nav
        daily[f"gross_exposure_{suffix}"] = exposure
        daily[f"n_positions_{suffix}"] = positions
        daily[f"k200_ret_matched_{suffix}"] = matched
        daily[f"k200_nav_matched_{suffix}"] = np.cumprod(1 + matched)
        orders, events = ledgers(data, candidate, result, key, fee)
        all_orders[cost] = orders
        all_events.append(events)
        audit[str(cost)] = ledger_audit(data, orders, nav, fee)
        orders.to_csv(folder / f"orders_{suffix}.csv", index=False)
        closed = events[~events.unclosed] if len(events) else events
        metrics.extend([
            {"series": scheme, "cost_bp": cost, **performance(nav, ret, cd),
             "n_entries": len(events), "n_trades_ge_half": int((events.allocation >= .5).sum()) if len(events) else 0,
             "n_unclosed": int(events.unclosed.sum()) if len(events) else 0,
             "n_quarters_traded": int(events.budget_quarter.nunique()) if len(events) else 0,
             "win_rate": float((closed.net_return > 0).mean()) if len(closed) else None,
             "avg_exposure": exposure.mean(), "n_exposed_return_days": int(active.sum())},
            {"series": "KOSPI200 동일 노출일", "cost_bp": cost,
             **performance(np.cumprod(1 + matched), matched, cd),
             "avg_exposure": np.mean(active), "n_exposed_return_days": int(active.sum())},
        ])
    daily["gross_exposure"] = daily.gross_exposure_50bp
    daily["n_positions"] = daily.n_positions_50bp
    daily.to_csv(folder / "daily_returns.csv", index=False)
    events = pd.concat(all_events, ignore_index=True)
    events.to_csv(folder / "event_pnl.csv", index=False)
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    a, b = all_orders[50], all_orders[80]
    column_names = ["event_id", "direction", "fill_date"]
    audit["same_execution_list_50_80"] = (
        (len(a) == len(b) == 0) or (len(a) == len(b) and a[column_names].equals(b[column_names]))
    )
    if scheme == "B":
        budgets, groups = candidate[-2:]
        budget_map = dict(zip(groups.astype(str), budgets))
        quarter_rows = []
        for q in dates.to_period("Q").unique():
            for cost in (50, 80):
                e = events[(events.budget_quarter == str(q)) & (events.cost_bp == cost)] if len(events) else events
                quarter_rows.append({
                    "quarter": str(q), "cost_bp": cost, "N_q": budget_map.get(str(q), 0),
                    "actual_entries": len(e), "n_trades_ge_half": int((e.allocation >= .5).sum()) if len(e) else 0,
                    "mean_assigned_weight": e.weight_of_previous_nav.mean() if len(e) else None,
                    "mean_target_weight": float((1 / e.target_denominator).mean()) if len(e) else None,
                    "mean_allocation_to_target": e.allocation.mean() if len(e) else None,
                    "mean_exposure_on_calendar_quarter": daily.loc[
                        dates.to_period("Q") == q, f"gross_exposure_{cost}bp"
                    ].mean(),
                })
        pd.DataFrame(quarter_rows).to_csv(folder / "quarterly_budget.csv", index=False)
    (folder / "ledger_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return daily, all_orders, audit
