# research

v1 재현 검증과 v2 규칙을 정한 분석 스크립트입니다. 팀 프로젝트 폴더 구조(`data/README.md`)에서 실행했던 그대로 보관했고, 경로만 `QUANTIFI_ROOT` 환경변수로 바꿨습니다.

| 파일 | 내용 | 결과 |
|---|---|---|
| `rdme_original_age_control.py` | v1에서 R&D 공시 경과기간별 포지션 수와 수익 기여, 오래된 포지션 제거 효과 | `results/figures/v1_stale_rnd_nav.png` |
| `rdme_top30_recent_calendar.py` | 시총 상위 30% + 최근 공시 제한 (군집 전 필터) | |
| `rdme_multiyear_clean_backtest.py` | R&D 정제 변형 (25% 검증 제거, 단위 튐 검증, 12개월 제한) | `results/figures/rnd_cleaning_variants.png` |
| `ext_loader.py` | 패키지 → DataGuide → KRX 데이터 연결 (2026-11까지) | |
| `select_only.py` | 군집은 그대로, 선정 단계에만 공시 제한 (12·13·15·18개월, 법정 기한 규칙) | `results/figures/select_only_fresh.png`, `disclosure_rule_sensitivity.png` |
| `gen_labels.py` | 노이즈 시드별 Louvain 군집 라벨 생성 | |
| `consensus.py` | 20회 공동배정으로 합의 군집 생성 (A: 시드 1~20, B: 21~40) | |
| `cluster_variants.py` | 군집 대안 7개 비교 (Louvain 1회, 군집 없음, WICS, FICS, 합의, 앙상블 비중 평균, 앙상블 30종목) | `results/figures/cluster_alternatives.png` |

실행 순서(군집 대안): `gen_labels.py` → `consensus.py` → `cluster_variants.py`.
