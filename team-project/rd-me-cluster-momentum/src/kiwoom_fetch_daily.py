"""키움 모의투자 API로 일봉(수정주가·거래대금)을 받아 CSV로 저장 — 조회 전용, 주문 없음.

월간 실행 때 DataGuide/KRX 데이터 이후 구간(2026-12 이후)을 채우는 데 씁니다.
한 번 실행에 --n 종목씩 받으므로(약 0.3초/종목), 여러 번 나눠 실행하세요.

사용 예 (이 파일이 있는 폴더에서):
  python3 kiwoom_fetch_daily.py --codes rdme_universe_codes.csv --start 0 --n 400 --since 20261101 --out kiwoom_daily
  python3 kiwoom_fetch_daily.py --codes rdme_universe_codes.csv --start 400 --n 400 ...
출력: <out>/part_<start>.csv  (date, code, close, trdval_mil)
  close: 수정주가 종가(원), trdval_mil: 거래대금(백만원)
"""
import argparse, csv, json, time, urllib.request, urllib.error
from datetime import date
from pathlib import Path

BASE = "https://mockapi.kiwoom.com"   # 조회만 하므로 모의투자 서버 사용
HERE = Path(__file__).resolve().parent


def load_env(p):
    d = {}
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1); d[k.strip()] = v.strip().strip('"').strip("'")
    return d


def post(path, body, api_id=None, token=None):
    h = {"Content-Type": "application/json;charset=UTF-8"}
    if api_id: h["api-id"] = api_id
    if token: h["authorization"] = "Bearer " + token
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"return_code": e.code, "return_msg": e.read().decode(errors="replace")[:200]}
    except Exception as e:                      # timeouts, connection resets: let the retry loop handle them
        return {"return_code": -1, "return_msg": str(e)[:200]}


def num(x):
    try:
        return abs(int(str(x).replace(",", "").replace("+", "").replace("-", "") or 0))
    except ValueError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--since", default="20261101")
    ap.add_argument("--base-dt", default=date.today().strftime("%Y%m%d"))
    ap.add_argument("--out", default=str(HERE / "kiwoom_daily"))
    ap.add_argument("--env", default="kiwoom_모의.env", help="APP_KEY, APP_SECRET 두 줄짜리 키 파일 (저장소에 올리지 마세요)")
    a = ap.parse_args()

    codes = [r["code"] for r in csv.DictReader(open(a.codes, encoding="utf-8-sig"))][a.start:a.start + a.n]
    e = load_env(a.env)
    tok = post("/oauth2/token", {"grant_type": "client_credentials", "appkey": e["APP_KEY"], "secretkey": e["APP_SECRET"]}).get("token")
    if not tok:
        raise SystemExit("토큰 발급 실패")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, fail = [], []
    for c in codes:
        for attempt in range(4):            # rate limits show up as non-zero return codes; back off and retry
            r = post("/api/dostk/chart", {"stk_cd": c, "base_dt": a.base_dt, "upd_stkpc_tp": "1"}, "ka10081", tok)
            bars = r.get("stk_dt_pole_chart_qry") or []
            if r.get("return_code") in (0, "0") and bars:
                break
            time.sleep(1.0 + attempt)
        else:
            fail.append(c)
        for b in bars:
            if b.get("dt", "") >= a.since:
                rows.append([b["dt"], c, num(b.get("cur_prc")), num(b.get("trde_prica"))])
        time.sleep(0.35)
    with open(out / f"part_{a.start:05d}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["date", "code", "close", "trdval_mil"]); w.writerows(rows)
    print(f"{len(codes)}종목 조회, {len(rows)}행 저장, 실패 {len(fail)}: {fail[:10]}")


if __name__ == "__main__":
    main()
