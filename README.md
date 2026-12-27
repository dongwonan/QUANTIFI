# QUANTIFI

QUANTIFI 퀀트 학회에서 진행한 국내 주식 퀀트 전략 연구입니다. 목표는 KOSPI200보다 위험 대비 성과가 좋은 전략, 특히 **Sharpe 1 이상, MDD 20% 이내**인 전략을 찾는 것입니다.

## 팀 프로젝트

### [R&D/시총 × 군집 모멘텀 롱숏](team-project/rd-me-cluster-momentum/)

시가총액 상위 30% R&D 기업 중, 같은 군집(주가 동조 집단) 평균보다 R&D를 많이 쓰고 시총 대비 R&D가 높은 종목을 사고, 반대 종목을 파는 롱숏 전략입니다.

| 버전 | 내용 | Sharpe | MDD |
|---|---|---:|---:|
| [v1](team-project/rd-me-cluster-momentum/v1/) | 원본 전략 (팀원 seossu, 원 커밋 기록 포함) | 1.28 | −10.0% |
| [v2](team-project/rd-me-cluster-momentum/) | 법정 공시 기한 반영, Louvain 20회 앙상블 (2015-02 ~ 2026-11) | 0.77 | −24.75% |

v2에서 성과가 낮아진 이유는 [v2 업데이트 보고서](team-project/rd-me-cluster-momentum/docs/v2_업데이트_보고서.md)에 정리했습니다. 매월 [운용보고서](team-project/rd-me-cluster-momentum/reports/)와 선정 종목을 올립니다.

## 개인 프로젝트

### [캘린더 이벤트 전략](personal-project/calendar-event-strategies/)

실적 발표, 한미 연합훈련, MSCI 정기변경, CES처럼 날짜가 정해진 이벤트를 노리는 전략 4개입니다. 2010~2022년 자료로 규칙을 정해 동결한 뒤 2023년 이후에 그대로 적용했습니다.

| 통합 계좌 (실적 기대 + 방산) | CAGR | Sharpe | MDD |
|---|---:|---:|---:|
| IS 2010 ~ 2022 (50bp) | 15.28% | 1.25 | −16.4% |
| OOS 2023 ~ 2026-11 (50bp, 참고값) | 17.98% | 1.04 | −24.4% |

## 저장소 구조

```
QUANTIFI/
├── team-project/
│   └── rd-me-cluster-momentum/       # v1 원본 → v2 → 월간 운용보고서
└── personal-project/
    └── calendar-event-strategies/    # 캘린더 이벤트 전략 4종 + 통합 계좌
```

태그 `v1.0`, `v2.0`으로 팀 프로젝트의 각 버전 시점을 볼 수 있습니다. 원천 데이터(DataGuide, KRX, OpenDART)는 라이선스 때문에 포함하지 않았습니다.
