# 💳 신용카드 이탈 예측 & 리텐션 대시보드

**AI Business Challenge 2027 · 부산대학교 AI비즈니스(091) Term Project**
경영학과 202043274 이종근

> 단순한 이탈 예측 모델이 아니라, 카드사 마케터·CRM 담당자가 **고객 이탈 확률과 기대 손실(LTV)을 진단하고,
> 한정된 예산 안에서 최적의 리텐션 오퍼와 기대 ROI를 즉시 시뮬레이션하는 의사결정 지원 웹앱**입니다.

- **배포 주소:** https://ai-biz-challenge-2027.streamlit.app
- **접속 비밀번호:** `kmis`

---

## 1. 실행 방법

### Streamlit Community Cloud (배포본)
위 배포 주소에 접속해 비밀번호 `kmis`를 입력합니다.

### 로컬 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 2. 주요 기능 (4개 탭)

| 탭 | 내용 |
|---|---|
| 📊 경영 요약 | 전체 고객 수, 과거 이탈률, 고위험군 규모, 연간·3년 LTV 기준 기대 손실, 위험 등급별 요약 |
| 🔍 이탈 요인 분석 | 유지 vs 이탈 고객 평균 비교, 변수별 분포·구간별 이탈률 탐색, 특성 중요도 Top 10, 3개 모델 성능 비교(ROC 곡선 포함) |
| 🎯 개별 고객 예측 | 고객 정보를 슬라이더/셀렉트로 입력 → 실시간 이탈 확률·위험 등급(안전/주의/고위험)·주요 근거·맞춤 리텐션 오퍼와 기대 순효과(ROI) |
| 💰 캠페인 ROI 플래너 | 예산(1,000만~1억 원), 고객당 비용, 예상 유지율을 조절 → 우선 타깃 고객 수, 구출 예상 고객, 방어 기대 LTV, 순이익·ROI, 민감도 분석, 타깃 리스트 CSV 다운로드 |

모든 머신러닝은 `scikit-learn`으로 앱 안에서 직접 학습하며, 외부 API 키 없이 동작합니다.

## 3. 데이터

- **원천:** Kaggle *Credit Card customers* (Sakshi Goyal, CC0 Public Domain)
  - https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers
- **수집:** Kaggle 직접 다운로드 대신 공개 GitHub 미러
  (`https://raw.githubusercontent.com/nicoardimas/Credit_Card_Customer_Churn/main/BankChurners.csv`)에서
  2026-12-20에 내려받아 `data/BankChurners.csv`로 저장했습니다.
- **규모:** 10,127행 × 21열 (고객 식별자 `CLIENTNUM`, 이탈 여부 `Attrition_Flag`, 수치형 14개, 범주형 5개)
  - Kaggle 원본에 포함된 Naive Bayes 파생 2열은 원 출처에서도 "사용하지 말 것"으로 안내되어 있어 제외했습니다.
  - 결측치 없음.
- **타깃:** `Attrition_Flag == 'Attrited Customer'` → 1(이탈), `Existing Customer` → 0(유지)
  - 이탈 1,627명(16.07%) · 유지 8,500명(83.93%)의 불균형 데이터

### 전처리
- `CLIENTNUM`은 식별자이므로 모델 입력에서 제외
- 수치형 14개: `StandardScaler`
- 범주형 5개(성별·학력·결혼·소득 구간·카드 등급): `OneHotEncoder(handle_unknown='ignore')`
- 학습 80%(8,101명) / 테스트 20%(2,026명), 이탈 비율 유지(`stratify`), `random_state=42`

## 4. 머신러닝 모델 성능 (테스트 데이터 2,026명, 이탈 판정 기준 0.5)

| 모델 | 정확도 | 정밀도 | 재현율 | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.900 | 0.768 | 0.538 | 0.633 | 0.917 |
| Random Forest | 0.947 | 0.936 | 0.720 | 0.814 | 0.980 |
| **Gradient Boosting (최종)** | **0.962** | **0.956** | **0.800** | **0.871** | **0.987** |

- 최종 모델은 Gradient Boosting이며, 성능 평가 후 전체 10,127명으로 한 번 더 학습해 포트폴리오 점수(이탈확률)를 계산합니다.
- 변수 중요도 상위: 연간 거래 건수(33.6%) · 연간 거래 금액(19.8%) · 리볼빙 잔액(18.0%) · 거래건수 Q4/Q1 변화율(10.3%) · 보유 상품 수(9.0%)

## 5. 비즈니스 가정 (모두 가정치이며 앱 사이드바·각 화면에 표시)

- 환율 1달러 = 1,350원
- 카드사 가맹점 수수료 수익률 1.8% (보수적 가정)
- 연회비: Blue 0원 / Silver 3만 원 / Gold 10만 원 / Platinum 30만 원
- 연간 기여이익 = 연간 거래 금액(USD) × 1,350원 × 1.8% + 연회비
- 고객 LTV = 연간 기여이익 × 3년
- 리텐션 오퍼 비용·이탈확률 감소율(상대), 캠페인 비용·예상 유지율은 화면에 명시된 시나리오 가정

## 6. 파일 구조

```
.
├── app.py                  # Streamlit 앱 (비밀번호 게이트 + 4개 탭)
├── requirements.txt
├── data/
│   └── BankChurners.csv    # Kaggle Credit Card customers (10,127행)
├── .streamlit/
│   └── config.toml         # 라이트 테마 고정
└── README.md
```
