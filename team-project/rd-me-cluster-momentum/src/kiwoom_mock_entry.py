"""R&D 롱숏 v2 월간 진입 — 키움 REST API 모의투자 전용 주문 스크립트.

무엇을 하나
  1) 키움 모의투자 계좌(키 파일 예: kiwoom_모의.env)로 롱 종목을 시장가 매수합니다.
  2) 숏 종목은 키움 REST API에 대주(공매도) 주문 기능이 없어서 주문하지 않고,
     영웅문 모의투자에서 직접 넣을 수 있는 주문표(CSV)만 만듭니다.

안전장치
  - 접속 주소가 키움 모의투자 서버(mockapi.kiwoom.com)로 고정돼 있어 실전 계좌로는 주문이 나가지 않습니다.
  - 기본은 연습 모드(주문 계획만 출력)입니다. 실제로 모의 주문을 보내려면 --execute 를 붙이세요.
  - 키 파일 이름에 '모의'가 없으면 실행을 멈춥니다. 키 값은 화면에 출력하지 않습니다.

사용법 (맥 터미널, 이 파일이 있는 폴더에서)
  연습:  python3 kiwoom_mock_entry.py
  실행:  python3 kiwoom_mock_entry.py --execute
  옵션:  --capital 100000000   롱 투입 목표 금액(기본 1억, 주문가능금액의 97%를 넘지 않게 자동 축소)
         --env kiwoom_모의.env          (APP_KEY=..., APP_SECRET=... 두 줄. 저장소에 올리지 마세요)
         --csv ../portfolios/2026-12_long30_short30.csv

권장 시각: 08:40~08:59 실행 → 시장가 주문이 장 시작 동시호가에 들어가 09:00 시가로 체결됩니다.
키움 REST API는 등록된 IP에서만 접속되므로, 키를 발급받을 때 등록한 IP의 컴퓨터에서 실행하세요.
"""
import argparse, csv, json, math, sys, time, urllib.request, urllib.error
from datetime import datetime
from pathlib import Path

BASE = "https://mockapi.kiwoom.com"          # 모의투자 전용. 바꾸지 마세요.
HERE = Path(__file__).resolve().parent


def load_env(path: Path) -> dict:
    if "모의" not in path.name:
        sys.exit(f"중단: 키 파일 이름에 '모의'가 없습니다 ({path.name}). 모의투자 키만 사용합니다.")
    d = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip().strip('"').strip("'")
    if not d.get("APP_KEY") or not d.get("APP_SECRET"):
        sys.exit("중단: 키 파일에 APP_KEY / APP_SECRET 이 없습니다.")
    return d


def post(path, body, api_id=None, token=None):
    assert BASE == "https://mockapi.kiwoom.com"
    h = {"Content-Type": "application/json;charset=UTF-8"}
    if api_id:
        h["api-id"] = api_id
    if token:
        h["authorization"] = "Bearer " + token
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"return_code": e.code, "return_msg": e.read().decode(errors="replace")[:300]}


def to_int(x):
    try:
        return abs(int(str(x).replace(",", "").replace("+", "").replace("-", "") or 0))
    except ValueError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="실제로 모의 주문을 보냅니다")
    ap.add_argument("--capital", type=float, default=1e8)
    ap.add_argument("--env", default="kiwoom_모의.env")
    ap.add_argument("--csv", required=True, help="rdme_v2_monthly_select.py 출력 CSV")
    a = ap.parse_args()

    now = datetime.now()
    if a.execute and not (now.weekday() < 5 and (8, 30) <= (now.hour, now.minute) <= (15, 20)):
        sys.exit("중단: 평일 08:30~15:20 사이에만 --execute 로 주문합니다.")

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    longs = [r for r in rows if r["방향"] == "롱"]
    shorts = [r for r in rows if r["방향"] == "숏"]

    env = load_env(Path(a.env))
    t = post("/oauth2/token", {"grant_type": "client_credentials", "appkey": env["APP_KEY"], "secretkey": env["APP_SECRET"]})
    token = t.get("token")
    if not token:
        sys.exit(f"토큰 발급 실패: {t.get('return_code')} {t.get('return_msg')}")

    dep = post("/api/dostk/acnt", {"qry_tp": "3"}, "kt00001", token)
    avail = to_int(dep.get("ord_alow_amt"))
    budget = min(a.capital, avail * 0.97) if avail else a.capital
    print(f"[계좌] 주문가능금액 {avail:,}원 → 롱 투입 목표 {budget:,.0f}원")

    def price(code):
        r = post("/api/dostk/stkinfo", {"stk_cd": code}, "ka10001", token)
        time.sleep(0.25)
        return to_int(r.get("cur_prc")), r.get("stk_nm", "")

    plan = []
    for r in longs:
        p, nm = price(r["코드"])
        w = float(r["레그내비중"])
        q = math.floor(w * budget / p) if p else 0
        plan.append(dict(code=r["코드"], name=r["종목"], weight=w, price=p, qty=q, amount=q * p))
    print(f"\n[롱 매수 계획] {len(plan)}종목, 합계 {sum(x['amount'] for x in plan):,}원")
    for x in plan:
        print(f"  {x['name']:<12} {x['code']}  비중 {x['weight']*100:5.2f}%  현재가 {x['price']:>9,}  수량 {x['qty']:>5}  금액 {x['amount']:>11,}")

    # 숏 주문표 (영웅문 모의투자에서 직접 입력)
    sheet = HERE / f"숏_주문표_{now:%Y%m%d}.csv"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.writer(f)
        w_.writerow(["종목", "코드", "레그내비중", "현재가", "수량(1억기준)", "금액"])
        for r in shorts:
            p, _ = price(r["코드"])
            wt = float(r["레그내비중"])
            q = math.floor(wt * 1e8 / p) if p else 0
            w_.writerow([r["종목"], r["코드"], f"{wt:.4f}", p, q, q * p])
    print(f"\n[숏] 키움 REST API에는 대주(공매도) 주문이 없어 주문하지 않았습니다. 주문표: {sheet.name}")

    if not a.execute:
        print("\n연습 모드였습니다. 실제 모의 주문은 --execute 를 붙여 다시 실행하세요.")
        return

    log = []
    for x in plan:
        if x["qty"] <= 0:
            log.append({**x, "return_code": None, "return_msg": "수량 0, 건너뜀"}); continue
        body = {"dmst_stex_tp": "KRX", "stk_cd": x["code"], "ord_qty": str(x["qty"]), "ord_uv": "", "trde_tp": "3", "cond_uv": ""}
        r = post("/api/dostk/ordr", body, "kt10000", token)
        log.append({**x, "return_code": r.get("return_code"), "return_msg": r.get("return_msg"), "ord_no": r.get("ord_no")})
        print(f"  주문 {x['name']:<12} {x['qty']:>5}주 → {r.get('return_code')} {r.get('return_msg')}")
        time.sleep(0.3)
    out = HERE / f"모의주문_로그_{now:%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(1 for x in log if x.get("return_code") == 0)
    print(f"\n완료: {ok}/{len(log)}건 접수. 로그: {out.name}")


if __name__ == "__main__":
    main()
