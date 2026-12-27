# 데이터

원본 데이터는 용량과 데이터 제공처(DataGuide, KRX) 라이선스 때문에 저장소에 포함하지 않았습니다.
스크립트는 `QUANTIFI_ROOT` 환경변수(기본 `../data/team_project`)나 `--root` 인자로 아래 구조의 폴더를 읽습니다.

```
team_project/
├── rdme_pkg/                          # v1 코드와 데이터
│   ├── rd_me_MST_전략.py              # v1 전략 (https://github.com/seossu/rd-me-cluster-momentum)
│   ├── rd_me_MST_전략_중위값.py        # v1 함수를 불러와 데이터 경로를 연결하는 어댑터 (팀 패키지)
│   └── data/                          # v1 data/README.md의 파일들 + 수정주가·시가총액·거래대금
├── data_2010_20261124/                # DataGuide 확장 (수정주가, 시가총액, 거래대금; ~2026-11-03)
│   ├── 수정주가(현금배당포함).csv
│   ├── 시가총액(백만원)(일간, 1999~).csv
│   └── 코스피코스닥_거래대금.csv
└── backtests/repro_20261201/
    └── krx_daily_20260831_20261130.csv   # KRX 일별 (date, code, name, market, close, mktcap, trdval, shares)
```

2026-12 이후 구간은 `src/kiwoom_fetch_daily.py`로 받은 키움 일봉(`part_*.csv`: date, code, close, trdval_mil)을 `--kiwoom-dir`로 넘겨 이어 붙입니다.

`universe_codes.csv`는 종목코드(`code6`)와 종목명(`name`) 대응표이고, R&D는 v1과 같은 `rnd_merged.parquet`(DART 사업보고서 연구개발비)를 씁니다.
