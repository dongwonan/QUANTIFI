# QUANTIFI

QUANTIFI 퀀트 학회에서 진행한 국내 주식 퀀트 전략 연구입니다. 목표는 KOSPI200보다 위험 대비 성과가 좋은 전략, 특히 **Sharpe 1 이상, MDD 20% 이내**인 전략을 찾는 것입니다.

각 전략 폴더에는 전략 설명(README), 실행 노트북(ipynb), 투자제안서(PPT)가 있습니다.

## 팀 프로젝트 — R&D/시총 × 군집 모멘텀 롱숏

시가총액 상위 30% R&D 기업 중, 주가가 함께 움직이는 군집 안에서 R&D 규모가 큰 종목을 사고 작은 종목을 파는 월간 롱숏 전략입니다.

| 버전 | 내용 | 기간 | CAGR | Sharpe | MDD |
|---|---|---|---:|---:|---:|
| [v1](team-project/rd-me-cluster-momentum/) | 원본 전략 | 2015-02 ~ 2026-08 | 14.24% | 1.10 | −11.94% |
| [v2](team-project/rd-me-cluster-momentum/v2/) | 법정 공시 기한 규칙 + Louvain 20회 앙상블 | 2015-02 ~ 2026-11 | 8.99% | 0.77 | −24.75% |

월간 운용보고서는 [team-project/운용보고서](team-project/운용보고서/)에 있습니다.

## 개인 프로젝트 — 캘린더 이벤트 포트폴리오

실적 발표와 한미 연합훈련처럼 날짜를 미리 알 수 있는 이벤트를 앞두고 사서 이벤트 전에 파는 전략입니다. 2010~2022년 자료로 규칙을 정해 동결한 뒤 2023년 이후에 그대로 적용했습니다.

| [캘린더 이벤트](personal-project/calendar-event/) | CAGR | Sharpe | MDD |
|---|---:|---:|---:|
| IS 2010-01 ~ 2022-12 | 15.72% | 1.14 | −20.04% |
| OOS 2023-01 ~ 2026-11-20 | 14.98% | 0.75 | −20.37% |

Sharpe는 CD91 금리를 뺀 기준입니다. 구성 전략(실적 기대, 연합훈련 방산)과 보류한 CES 전략은 각각 하위 폴더에 따로 있습니다.

## 구조

```
QUANTIFI/
├── team-project/
│   ├── rd-me-cluster-momentum/
│   │   ├── README.md · rdme_v1.ipynb
│   │   └── v2/
│   │       └── README.md · rdme_v2.ipynb
│   └── 운용보고서/
└── personal-project/
    └── calendar-event/
        ├── README.md · calendar_event.ipynb · 투자제안서.pptx   # 통합 계좌
        ├── pre-earnings/     README.md · pre_earnings.ipynb
        ├── joint-exercise/   README.md · joint_exercise.ipynb
        └── ces/              README.md · ces.ipynb             # IS 보류, OOS 참고
```

원천 데이터(DataGuide, KRX, DART)는 라이선스 때문에 포함하지 않았습니다. 데이터 목록과 출처는 각 README에 있습니다.
