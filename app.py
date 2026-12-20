# -*- coding: utf-8 -*-
"""
AI Business Challenge 2027
신용카드 이탈 예측 & 리텐션 대시보드 (Credit Card Churn & Retention Dashboard)

- 부산대학교 경영학과 202043274 이종근 / AI비즈니스(091) Term Project
- 데이터: Kaggle "Credit Card customers" (BankChurners.csv, 10,127명)
- 실행: streamlit run app.py     (접속 비밀번호: kmis)
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 기본 설정
# ---------------------------------------------------------------------------
PASSWORD = "kmis"  # 과제에서 지정한 접속 비밀번호
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "BankChurners.csv")

# 비즈니스 가정 (모두 "가정"임을 화면과 보고서에 명시)
USD_KRW = 1_350          # 1달러 = 1,350원 가정
INTERCHANGE_RATE = 0.018 # 카드사 가맹점 수수료 수익률 1.8% 가정 (보수적)
LTV_YEARS = 3            # 고객 관계 유지 기간 3년 가정
CARD_FEE = {"Blue": 0, "Silver": 30_000, "Gold": 100_000, "Platinum": 300_000}

# 위험 등급 기준
TIER_HIGH = 0.50   # 고위험
TIER_WARN = 0.20   # 주의

# 색상
NAVY = "#1F3A5F"
BLUE = "#2E6BE6"
TEAL = "#0E9F8B"
AMBER = "#D98A00"
RED = "#D9534F"
GRAY = "#8A94A6"
FONT = "Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif"

NUM_FEATURES = [
    "Customer_Age", "Dependent_count", "Months_on_book",
    "Total_Relationship_Count", "Months_Inactive_12_mon", "Contacts_Count_12_mon",
    "Credit_Limit", "Total_Revolving_Bal", "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
]
CAT_FEATURES = [
    "Gender", "Education_Level", "Marital_Status", "Income_Category", "Card_Category",
]

FEATURE_KR = {
    "Total_Trans_Ct": "연간 거래 건수",
    "Total_Trans_Amt": "연간 거래 금액",
    "Total_Revolving_Bal": "리볼빙(할부) 잔액",
    "Total_Relationship_Count": "보유 상품 수",
    "Total_Ct_Chng_Q4_Q1": "거래건수 Q4/Q1 변화율",
    "Total_Amt_Chng_Q4_Q1": "거래금액 Q4/Q1 변화율",
    "Contacts_Count_12_mon": "12개월 연락(문의) 횟수",
    "Months_Inactive_12_mon": "12개월 비활성 개월",
    "Customer_Age": "나이",
    "Months_on_book": "관계 유지 기간",
    "Avg_Open_To_Buy": "가용 한도",
    "Avg_Utilization_Ratio": "평균 이용률",
    "Credit_Limit": "신용 한도",
    "Dependent_count": "부양가족 수",
    "Gender": "성별",
    "Education_Level": "학력",
    "Marital_Status": "결혼 상태",
    "Income_Category": "소득 구간",
    "Card_Category": "카드 등급",
}

FEATURE_HINT = {
    "Total_Trans_Ct": "카드를 덜 쓸수록 이탈 위험이 커집니다.",
    "Total_Trans_Amt": "거래 금액이 줄어드는 고객은 이탈 신호일 수 있습니다.",
    "Total_Revolving_Bal": "리볼빙을 거의 쓰지 않는 고객은 카드사 수익 기여가 낮아 이탈이 많았습니다.",
    "Total_Relationship_Count": "보유 상품이 적을수록 관계가 얕아 이탈에 취약합니다.",
    "Total_Ct_Chng_Q4_Q1": "최근 분기 거래 건수가 급감한 고객은 주의가 필요합니다.",
    "Total_Amt_Chng_Q4_Q1": "최근 분기 거래 금액이 줄어든 고객은 주의가 필요합니다.",
    "Contacts_Count_12_mon": "문의·연락이 잦은 고객은 불만이 쌓였을 가능성이 있습니다.",
    "Months_Inactive_12_mon": "비활성 기간이 길수록 이탈 위험이 커집니다.",
    "Avg_Utilization_Ratio": "카드 이용률이 낮은 고객은 이탈이 많았습니다.",
}

# 리텐션 오퍼 목록 (비용·유지 효과는 모두 "가정"이며 화면에 명시)
# uplift = 오퍼를 받은 고객의 이탈확률이 상대적으로 감소하는 비율
OFFERS = [
    {"name": "캐시백 5% (3개월)", "cost": 25_000, "uplift": 0.30,
     "fit": "거래가 줄었거나 거래 건수가 적은 고객"},
    {"name": "포인트 2배 적립 (3개월)", "cost": 15_000, "uplift": 0.20,
     "fit": "카드를 꾸준히 쓰지만 혜택을 찾는 고객"},
    {"name": "연회비 면제 (1년)", "cost": 25_000, "uplift": 0.18,
     "fit": "혜택 대비 연회비 부담을 느끼는 고객"},
    {"name": "신용한도 상향", "cost": 5_000, "uplift": 0.12,
     "fit": "한도가 낮거나 이용률이 높은 고객"},
    {"name": "전담 상담원 배정", "cost": 40_000, "uplift": 0.28,
     "fit": "연락(문의)이 잦아 불만 가능성이 큰 고객"},
    {"name": "자동이체·결제 혜택 안내", "cost": 8_000, "uplift": 0.14,
     "fit": "거래가 뜸해진 고객"},
]

EDUCATION_LEVELS = ["Graduate", "High School", "Uneducated", "College", "Post-Graduate", "Doctorate", "Unknown"]
MARITAL_STATUSES = ["Married", "Single", "Divorced", "Unknown"]
INCOME_CATEGORIES = ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"]
CARD_CATEGORIES = ["Blue", "Silver", "Gold", "Platinum"]

# 예시 고객 (실제 데이터에서 발췌한 프로필)
PRESETS = {
    "안전형": {
        "sim_age": 47, "sim_gender": "F", "sim_dependents": 4, "sim_education": "Graduate",
        "sim_marital": "Single", "sim_income": "Less than $40K", "sim_card": "Blue",
        "sim_months_book": 37, "sim_rel_count": 4, "sim_inactive": 3, "sim_contacts": 2,
        "sim_credit": 1440, "sim_revolving": 780, "sim_amt_chng": 0.66, "sim_trans_amt": 4422,
        "sim_trans_ct": 59, "sim_ct_chng": 0.84,
    },
    "주의형": {
        "sim_age": 53, "sim_gender": "M", "sim_dependents": 3, "sim_education": "High School",
        "sim_marital": "Married", "sim_income": "$60K - $80K", "sim_card": "Blue",
        "sim_months_book": 47, "sim_rel_count": 5, "sim_inactive": 2, "sim_contacts": 2,
        "sim_credit": 1440, "sim_revolving": 0, "sim_amt_chng": 0.78, "sim_trans_amt": 2184,
        "sim_trans_ct": 53, "sim_ct_chng": 0.83,
    },
    "고위험형": {
        "sim_age": 46, "sim_gender": "M", "sim_dependents": 2, "sim_education": "Doctorate",
        "sim_marital": "Married", "sim_income": "$80K - $120K", "sim_card": "Blue",
        "sim_months_book": 29, "sim_rel_count": 1, "sim_inactive": 2, "sim_contacts": 5,
        "sim_credit": 17667, "sim_revolving": 0, "sim_amt_chng": 0.57, "sim_trans_amt": 1775,
        "sim_trans_ct": 42, "sim_ct_chng": 0.56,
    },
}

# ---------------------------------------------------------------------------
# 공통 스타일
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1380px;}
html, body, [class*="st-"], [class*="css"] {font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', 'Noto Sans KR', sans-serif;}
.hero {background: linear-gradient(120deg, #13294B 0%, #24487E 100%); color: #FFFFFF;
       padding: 22px 28px; border-radius: 16px; margin-bottom: 14px;}
.hero-title {font-size: 1.62rem; font-weight: 800; margin: 0 0 6px 0; color: #FFFFFF; letter-spacing: -0.5px;}
.hero-sub {font-size: 0.94rem; color: #D5E2F5; margin: 0; line-height: 1.5;}
.kpi-card {background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 12px;
           padding: 14px 16px 12px 16px; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
           min-height: 108px; margin-bottom: 4px;}
.kpi-label {font-size: 0.80rem; color: #5B6577; font-weight: 700; letter-spacing: -0.2px;}
.kpi-value {font-size: 1.62rem; font-weight: 800; margin-top: 4px; line-height: 1.18; letter-spacing: -0.5px;}
.kpi-sub {font-size: 0.76rem; color: #7B8494; margin-top: 4px; line-height: 1.35;}
.insight {background: #FFFFFF; border: 1px solid #E3E8EF; border-left: 4px solid #2E6BE6;
          border-radius: 10px; padding: 12px 15px; margin-bottom: 10px; font-size: 0.91rem;
          color: #1F2937; line-height: 1.55;}
.insight b {color: #13294B;}
.badge {display: inline-block; padding: 4px 14px; border-radius: 999px; font-size: 0.9rem; font-weight: 800;}
.badge-safe {background: #E3F5EC; color: #177A52;}
.badge-warn {background: #FFF3D6; color: #9A6500;}
.badge-risk {background: #FDE5E4; color: #B43733;}
.prob-num {font-size: 2.9rem; font-weight: 800; line-height: 1.05; letter-spacing: -1px;}
.prob-cap {font-size: 0.82rem; color: #5B6577; font-weight: 700;}
.bar-bg {background: #EDF1F6; border-radius: 999px; height: 14px; width: 100%; margin-top: 8px;}
.bar-fill {border-radius: 999px; height: 14px;}
.section-title {font-size: 1.08rem; font-weight: 800; color: #13294B; margin: 6px 0 2px 0;}
.note {font-size: 0.80rem; color: #6B7280; line-height: 1.5;}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
</style>
"""


def kpi_card(col, label, value, sub="", color=NAVY):
    """KPI 카드 하나를 HTML로 그린다."""
    col.markdown(
        f"""<div class="kpi-card" style="border-top: 4px solid {color};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color};">{value}</div>
        <div class="kpi-sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def style_fig(fig, height=360, title=None, showlegend=True):
    """모든 차트에 공통으로 적용하는 레이아웃."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family=FONT, color="#1F2937", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=46 if title else 16, b=10),
        title=dict(text=title, font=dict(size=15, color=NAVY)) if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1) if showlegend else None,
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(gridcolor="#EDF1F6", zeroline=False)
    fig.update_yaxes(gridcolor="#EDF1F6", zeroline=False)
    return fig


def won(x):
    """원화 표기: 1만 원 이상은 '만 원' 단위, 그 미만은 원."""
    if abs(x) >= 10_000:
        return f"{x / 10_000:,.0f}만 원"
    return f"{x:,.0f}원"


def eok(x):
    """억 원 표기."""
    return f"{x / 1e8:.2f}억 원"


def won_short(x):
    """카드 폭이 좌을 때 쓰는 짧은 원화 표기: 53,071원 → 5.3만 원."""
    if abs(x) >= 10_000:
        return f"{x / 10_000:,.1f}만 원"
    return f"{x:,.0f}원"


# ---------------------------------------------------------------------------
# 데이터 로딩 및 모델 학습 (캐시)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    """CSV를 읽고 파생 변수(이탈 여부, 연간 기여이익, LTV)를 만든다."""
    raw = pd.read_csv(DATA_PATH)
    df = raw.drop(columns=["CLIENTNUM", "Attrition_Flag"]).copy()
    # CLIENTNUM은 단순 식별자라 모델 입력에서는 제외하지만, 타깃 리스트에는 남겨 둔다.
    df.insert(0, "CLIENTNUM", raw["CLIENTNUM"])
    # Attrition_Flag → churn(0/1)
    df["churn"] = (raw["Attrition_Flag"] == "Attrited Customer").astype(int)
    return df


@st.cache_resource(show_spinner="처음 방문이라 모델을 학습하고 있습니다. 약 10초만 기다려 주세요…")
def train_models():
    """3개 모델 학습·비교 후, 최종 모델을 전체 데이터로 재학습해 점수를 매긴다."""
    df = load_data()
    df["annual_value"] = (
        df["Total_Trans_Amt"] * USD_KRW * INTERCHANGE_RATE
        + df["Card_Category"].map(CARD_FEE)
    ).round(0)
    df["ltv"] = df["annual_value"] * LTV_YEARS

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["churn"]

    # 클래스 비율(16%)을 유지하기 위해 stratify 사용
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    def make_preprocessor():
        return ColumnTransformer([
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ])

    model_specs = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": lambda: GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    metrics_rows = []
    roc_curves = {}
    for name, make_model in model_specs.items():
        pipe = Pipeline([("pre", make_preprocessor()), ("clf", make_model())])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics_rows.append({
            "모델": name,
            "정확도": accuracy_score(y_test, pred),
            "정밀도": precision_score(y_test, pred),
            "재현율": recall_score(y_test, pred),
            "F1 점수": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
        })
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_curves[name] = (fpr, tpr)

    metrics = pd.DataFrame(metrics_rows)
    best_name = metrics.loc[metrics["ROC-AUC"].idxmax(), "모델"]
    best_row = metrics.loc[metrics["ROC-AUC"].idxmax()].to_dict()

    # 최종 모델: 전체 데이터로 다시 학습해 모든 고객의 이탈확률을 계산
    final_pipe = Pipeline([("pre", make_preprocessor()), ("clf", model_specs[best_name]())])
    final_pipe.fit(X, y)
    proba_all = final_pipe.predict_proba(X)[:, 1]

    df["p"] = proba_all
    df["tier"] = np.select(
        [df["p"] >= TIER_HIGH, df["p"] >= TIER_WARN], ["고위험", "주의"], default="안전"
    )

    # 특성 중요도: 원-핫 인코딩된 컬럼을 원래 변수 이름으로 합치기
    importances = final_pipe.named_steps["clf"].feature_importances_
    feat_names = final_pipe.named_steps["pre"].get_feature_names_out()
    imp_series = pd.Series(importances, index=feat_names)

    def base_name(col):
        col = col.split("__", 1)[1]
        for c in sorted(CAT_FEATURES, key=len, reverse=True):
            if col.startswith(c + "_"):
                return c
        return col

    importance = imp_series.groupby(base_name).sum().sort_values(ascending=False)

    return {
        "df": df,
        "metrics": metrics,
        "roc_curves": roc_curves,
        "best_name": best_name,
        "best_row": best_row,
        "importance": importance,
        "model": final_pipe,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


# ---------------------------------------------------------------------------
# 로그인 게이트
# ---------------------------------------------------------------------------
def login_gate():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if st.session_state.logged_in:
        return True

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.write("")
    st.write("")
    left, mid, right = st.columns([1, 1.3, 1])
    with mid:
        st.markdown(
            """<div class="hero" style="text-align:center; padding: 34px 26px;">
            <div style="font-size:2.2rem; margin-bottom:6px;">💳</div>
            <div class="hero-title" style="font-size:1.42rem;">신용카드 이탈 예측 &amp; 리텐션 대시보드</div>
            <p class="hero-sub" style="text-align:center;">
            카드사 마케터·CRM 담당자를 위한 의사결정 지원 도구<br>
            AI Business Challenge 2027 · 부산대학교 AI비즈니스(091)
            </p></div>""",
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown("#### 🔐 접속 비밀번호")
            st.caption("과제 제출용 앱입니다. 안내된 비밀번호를 입력해 주세요.")
            pw = st.text_input("비밀번호", type="password", placeholder="비밀번호를 입력하세요")
            if st.button("들어가기", type="primary", width="stretch"):
                if pw == PASSWORD:
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.error("비밀번호가 올바르지 않습니다. 다시 입력해 주세요.")
    return False


# ---------------------------------------------------------------------------
# 탭 1: 경영 요약 대시보드
# ---------------------------------------------------------------------------
def render_overview(df):
    st.markdown("### 📊 경영 요약 대시보드")
    st.caption("전체 고객의 이탈 현황과 위험 규모를 한눈에 봅니다. 모든 금액은 아래 '주요 가정'에 따른 추정치입니다.")

    n = len(df)
    churn_n = int(df["churn"].sum())
    churn_rate = churn_n / n
    safe = df[df["tier"] == "안전"]
    warn = df[df["tier"] == "주의"]
    high = df[df["tier"] == "고위험"]

    exp_loss_annual = (df["p"] * df["annual_value"]).sum()
    exp_loss_ltv = (df["p"] * df["ltv"]).sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_card(c1, "전체 고객 수", f"{n:,}명", "Kaggle 공개 데이터", BLUE)
    kpi_card(c2, "과거 이탈률", f"{churn_rate * 100:.1f}%", f"이탈 {churn_n:,}명 · 유지 {n - churn_n:,}명", RED)
    kpi_card(c3, "고위험군 (이탈확률 50%↑)", f"{len(high):,}명", f"전체의 {len(high) / n * 100:.1f}% · 주의군 {len(warn):,}명", AMBER)
    kpi_card(c4, "연간 기대 손실", eok(exp_loss_annual), "이탈확률 × 연간 기여이익", NAVY)
    kpi_card(c5, "3년 LTV 기대 손실", eok(exp_loss_ltv), "연간 기여이익의 3년 가정", NAVY)

    st.write("")
    left, right = st.columns([1, 1.35])

    with left:
        donut = go.Figure(
            go.Pie(
                labels=["유지 고객", "이탈 고객"],
                values=[n - churn_n, churn_n],
                hole=0.62,
                marker=dict(colors=[BLUE, RED], line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                textfont=dict(size=13),
                sort=False,
            )
        )
        donut.add_annotation(
            text=f"<b>이탈률</b><br><span style='font-size:22px'>{churn_rate * 100:.1f}%</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=13, color=NAVY),
        )
        donut.update_layout(showlegend=False)
        style_fig(donut, height=330, title="고객 구성 (총 10,127명)")
        st.plotly_chart(donut, config={"displayModeBar": False}, key="ov_donut")

    with right:
        tiers = ["안전", "주의", "고위험"]
        counts = [len(safe), len(warn), len(high)]
        colors = ["#2E9E6B", "#E8A317", "#D9534F"]
        loss_by_tier = [float((t["p"] * t["ltv"]).sum()) for t in [safe, warn, high]]

        fig = go.Figure(
            go.Bar(
                x=counts,
                y=tiers,
                orientation="h",
                marker_color=colors,
                text=[f"{c:,}명 ({c / n * 100:.1f}%)" for c in counts],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{x:,}명<extra></extra>",
            )
        )
        fig.update_layout(xaxis=dict(range=[0, max(counts) * 1.35], title="고객 수 (명)"))
        style_fig(fig, height=330, title="위험 등급별 고객 수 (모델 예측 기준)", showlegend=False)
        st.plotly_chart(fig, config={"displayModeBar": False}, key="ov_tier")

    st.write("")
    left2, right2 = st.columns([1.25, 1])
    with left2:
        st.markdown('<div class="section-title">위험 등급별 요약</div>', unsafe_allow_html=True)
        tier_tbl = pd.DataFrame({
            "등급": ["🟢 안전", "🟡 주의", "🔴 고위험"],
            "이탈확률 구간": [f"{TIER_WARN * 100:.0f}% 미만", f"{TIER_WARN * 100:.0f}% ~ {TIER_HIGH * 100:.0f}%", f"{TIER_HIGH * 100:.0f}% 이상"],
            "고객 수": [f"{len(safe):,}명", f"{len(warn):,}명", f"{len(high):,}명"],
            "평균 이탈확률": [f"{safe['p'].mean() * 100:.1f}%", f"{warn['p'].mean() * 100:.1f}%", f"{high['p'].mean() * 100:.1f}%"],
            "3년 기대 손실": [won(v) for v in loss_by_tier],
            "손실 비중": [f"{v / exp_loss_ltv * 100:.1f}%" for v in loss_by_tier],
        })
        st.dataframe(tier_tbl, hide_index=True, width="stretch")
        st.markdown(
            '<div class="note">※ 3년 기대 손실 = Σ(이탈확률 × 3년 LTV). 과거 이탈률(16.1%)과 모델 예측 기준 고위험군 비율은 다를 수 있습니다.</div>',
            unsafe_allow_html=True,
        )

    with right2:
        st.markdown('<div class="section-title">한눈에 보는 핵심 요약</div>', unsafe_allow_html=True)
        share = loss_by_tier[2] / exp_loss_ltv * 100
        st.markdown(
            f'<div class="insight">🔴 <b>고위험군 {len(high):,}명</b>이 전체 3년 기대 손실의 <b>{share:.0f}%</b>'
            f'({eok(loss_by_tier[2])})를 차지합니다. 예산을 이들에게 집중할 이유입니다.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="insight">💰 고위험 고객 1인당 평균 기대 손실은 <b>{won(loss_by_tier[2] / max(len(high), 1))}</b>입니다. '
            f'고객 1명을 붙잡는 비용보다 훨씬 큰 값어치가 있습니다.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="insight">📉 과거 이탈률은 <b>{churn_rate * 100:.1f}%</b>로 불균형 데이터입니다. '
            f'그래서 정확도만이 아니라 <b>ROC-AUC·F1</b>을 함께 보며 모델을 평가했습니다.</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 탭 2: 이탈 요인 분석
# ---------------------------------------------------------------------------
EDA_VARS = [
    "Total_Trans_Ct", "Total_Trans_Amt", "Total_Revolving_Bal", "Avg_Utilization_Ratio",
    "Contacts_Count_12_mon", "Months_Inactive_12_mon", "Total_Relationship_Count", "Total_Ct_Chng_Q4_Q1",
]

EDA_FMT = {
    "Total_Trans_Ct": "{:,.1f}건",
    "Total_Trans_Amt": "${:,.0f}",
    "Total_Revolving_Bal": "${:,.0f}",
    "Avg_Utilization_Ratio": "{:.1%}",
    "Contacts_Count_12_mon": "{:,.1f}회",
    "Months_Inactive_12_mon": "{:,.1f}개월",
    "Total_Relationship_Count": "{:,.1f}개",
    "Total_Ct_Chng_Q4_Q1": "{:.2f}",
}


def render_eda(df, art):
    st.markdown("### 🔍 이탈 요인 분석")
    st.caption("이탈한 고객과 유지된 고객은 무엇이 달랐을까요? 변수를 바꿔 가며 분포와 구간별 이탈률을 확인해 보세요.")

    co, ce = st.columns([1.05, 1])
    with co:
        st.markdown('<div class="section-title">① 유지 고객 vs 이탈 고객 평균 비교</div>', unsafe_allow_html=True)
        rows = []
        for f in EDA_VARS:
            keep_mean = df.loc[df["churn"] == 0, f].mean()
            ch_mean = df.loc[df["churn"] == 1, f].mean()
            diff = (ch_mean - keep_mean) / keep_mean * 100 if keep_mean != 0 else 0
            rows.append({
                "변수": FEATURE_KR[f],
                "유지 고객": EDA_FMT[f].format(keep_mean),
                "이탈 고객": EDA_FMT[f].format(ch_mean),
                "차이": f"{diff:+.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=330)
        st.markdown(
            '<div class="note">※ 이탈 고객은 거래 건수·거래 금액·리볼빙 잔액·이용률이 모두 낮고, 문의(연락) 횟수와 비활성 개월은 더 많았습니다.</div>',
            unsafe_allow_html=True,
        )

    with ce:
        st.markdown('<div class="section-title">② 변수별 분포와 구간별 이탈률</div>', unsafe_allow_html=True)
        var = st.selectbox("확인할 변수", EDA_VARS, format_func=lambda v: FEATURE_KR[v], key="eda_var")
        kept = df.loc[df["churn"] == 0, var]
        gone = df.loc[df["churn"] == 1, var]

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=kept, name="유지 고객", histnorm="percent", marker_color=BLUE, opacity=0.55, nbinsx=30))
        fig.add_trace(go.Histogram(x=gone, name="이탈 고객", histnorm="percent", marker_color=RED, opacity=0.70, nbinsx=30))
        fig.update_layout(barmode="overlay", xaxis_title=FEATURE_KR[var], yaxis_title="비중 (%)")
        style_fig(fig, height=330, title=None)
        st.plotly_chart(fig, config={"displayModeBar": False}, key="eda_hist")

        tmp = df[[var, "churn"]].copy()
        tmp["구간"] = pd.qcut(tmp[var].rank(method="first"), 5, labels=["하위 20%", "20~40%", "40~60%", "60~80%", "상위 20%"])
        by_bin = tmp.groupby("구간", observed=True)["churn"].agg(["mean", "size"])

        fig2 = go.Figure(
            go.Bar(
                x=list(by_bin.index),
                y=by_bin["mean"] * 100,
                marker_color=[RED if v >= df["churn"].mean() * 1.15 else BLUE for v in by_bin["mean"]],
                text=[f"{v * 100:.1f}%<br>({int(s):,}명)" for v, s in zip(by_bin["mean"], by_bin["size"])],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig2.add_hline(y=df["churn"].mean() * 100, line_dash="dash", line_color=GRAY,
                       annotation_text=f"전체 이탈률 {df['churn'].mean() * 100:.1f}%", annotation_position="top right")
        fig2.update_layout(yaxis=dict(title="이탈률 (%)", range=[0, by_bin["mean"].max() * 100 * 1.4]), xaxis_title=f"{FEATURE_KR[var]} 구간")
        style_fig(fig2, height=300, title=None, showlegend=False)
        st.plotly_chart(fig2, config={"displayModeBar": False}, key="eda_bin")

    st.divider()
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="section-title">③ 모델이 본 이탈 요인 — 특성 중요도 Top 10</div>', unsafe_allow_html=True)
        imp = art["importance"].head(10).sort_values(ascending=True)
        colors = [BLUE if i >= len(imp) - 3 else "#9DB4D8" for i in range(len(imp))]
        fig = go.Figure(
            go.Bar(
                x=imp.values * 100,
                y=[FEATURE_KR.get(i, i) for i in imp.index],
                orientation="h",
                marker_color=colors,
                text=[f"{v * 100:.1f}%" for v in imp.values],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            )
        )
        fig.update_layout(xaxis=dict(title="중요도 비중 (%)", range=[0, imp.values.max() * 100 * 1.22]))
        style_fig(fig, height=360, title=None, showlegend=False)
        st.plotly_chart(fig, config={"displayModeBar": False}, key="eda_imp")
        st.caption("Gradient Boosting 모델의 변수 중요도(원-핫 인코딩된 항목은 원래 변수로 합산). 거래 건수·거래 금액·리볼빙 잔액이 핵심입니다.")

    with right:
        st.markdown('<div class="section-title">④ 비즈니스 인사이트</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="insight">📌 <b>거래 건수가 가장 강한 신호</b><br>'
            '이탈 고객 평균 44.9건 vs 유지 고객 68.7건. 최근 거래가 뜸해진 고객을 먼저 찾아야 합니다.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="insight">💳 <b>리볼빙 잔액이 낮으면 이탈이 많음</b><br>'
            '유지 고객 평균 $1,257 vs 이탈 고객 $673. 카드사 수익에 기여하지 않는 고객일수록 떠나기 쉽습니다.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="insight">📞 <b>문의가 잦고 비활성이 길면 위험</b><br>'
            '연락 3회 이상·비활성 3개월 이상 고객에서 이탈률이 높았습니다. 관계 상품이 2개 이하인 고객의 이탈률은 25%를 넘습니다.</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown('<div class="section-title">⑤ 머신러닝 모델 성능 비교</div>', unsafe_allow_html=True)
    st.caption(
        f"전체 10,127명을 학습 {art['n_train']:,}명 / 테스트 {art['n_test']:,}명(20%)으로 나눠 비교했습니다. "
        "이탈 여부는 50% 기준으로 판정했습니다."
    )
    mleft, mright = st.columns([1.15, 1])
    with mleft:
        m = art["metrics"].copy()
        m_disp = m.copy()
        for c in ["정확도", "정밀도", "재현율", "F1 점수", "ROC-AUC"]:
            m_disp[c] = m_disp[c].map(lambda v: f"{v:.3f}")
        st.dataframe(m_disp, hide_index=True, width="stretch")
        br = art["best_row"]
        st.markdown(
            f'<div class="note">최고 성능은 <b>{art["best_name"]}</b>: ROC-AUC <b>{br["ROC-AUC"]:.3f}</b>, '
            f'정확도 <b>{br["정확도"] * 100:.1f}%</b>, F1 <b>{br["F1 점수"]:.3f}</b>. '
            '같은 특성으로 로지스틱 회귀보다 트리 기반 모델이 비선형 패턴을 잘 잡았습니다.</div>',
            unsafe_allow_html=True,
        )
    with mright:
        fig = go.Figure()
        curve_colors = {"Logistic Regression": "#9AA5B1", "Random Forest": TEAL, "Gradient Boosting": NAVY}
        for name, (fpr, tpr) in art["roc_curves"].items():
            auc = art["metrics"].loc[art["metrics"]["모델"] == name, "ROC-AUC"].values[0]
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc:.3f})",
                line=dict(color=curve_colors.get(name, BLUE), width=3 if name == art["best_name"] else 2),
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="무작위 추정", line=dict(color="#CBD5E1", dash="dash", width=1.5)))
        fig.update_layout(xaxis_title="위양성률 (False Positive Rate)", yaxis_title="재현율 (True Positive Rate)")
        style_fig(fig, height=330, title=None)
        st.plotly_chart(fig, config={"displayModeBar": False}, key="eda_roc")


# ---------------------------------------------------------------------------
# 탭 3: 개별 고객 이탈 예측 & 리텐션 처방
# ---------------------------------------------------------------------------
def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def build_customer_row():
    """입력값을 모델이 받는 1행 데이터프레임으로 조립한다."""
    credit = float(st.session_state.sim_credit)
    revolving = float(st.session_state.sim_revolving)
    utilization = min(max(revolving / credit, 0.0), 1.0) if credit > 0 else 0.0
    open_to_buy = max(credit - revolving, 0.0)
    row = {
        "Customer_Age": st.session_state.sim_age,
        "Gender": st.session_state.sim_gender,
        "Dependent_count": st.session_state.sim_dependents,
        "Education_Level": st.session_state.sim_education,
        "Marital_Status": st.session_state.sim_marital,
        "Income_Category": st.session_state.sim_income,
        "Card_Category": st.session_state.sim_card,
        "Months_on_book": st.session_state.sim_months_book,
        "Total_Relationship_Count": st.session_state.sim_rel_count,
        "Months_Inactive_12_mon": st.session_state.sim_inactive,
        "Contacts_Count_12_mon": st.session_state.sim_contacts,
        "Credit_Limit": credit,
        "Total_Revolving_Bal": revolving,
        "Avg_Open_To_Buy": open_to_buy,
        "Total_Amt_Chng_Q4_Q1": st.session_state.sim_amt_chng,
        "Total_Trans_Amt": st.session_state.sim_trans_amt,
        "Total_Trans_Ct": st.session_state.sim_trans_ct,
        "Total_Ct_Chng_Q4_Q1": st.session_state.sim_ct_chng,
        "Avg_Utilization_Ratio": utilization,
    }
    return pd.DataFrame([row])


def explain_drivers(row, df):
    """입력 고객이 유지/이탈 고객 평균 중 어디에 가까운지로 이유를 설명한다."""
    items = []
    for f in EDA_VARS:
        keep = df.loc[df["churn"] == 0, f].mean()
        ch = df.loc[df["churn"] == 1, f].mean()
        if ch == keep:
            continue
        ratio = (row[f].iloc[0] - keep) / (ch - keep)  # 0 = 유지 평균, 1 = 이탈 평균
        items.append((f, ratio))
    items.sort(key=lambda x: x[1], reverse=True)
    risky = [x for x in items if x[1] >= 0.6][:3]
    strong = [x for x in items if x[1] <= 0.3][-2:]
    return risky, strong


def render_simulator(df, art):
    st.markdown("### 🎯 개별 고객 이탈 예측 & 리텐션 처방")
    st.caption("고객 정보를 입력하면 실시간 이탈 확률과 위험 등급, 맞춤 리텐션 오퍼, 기대 순효과(ROI)를 보여 줍니다.")

    # 프리셋 버튼 (실제 데이터에서 가져온 예시 고객)
    b0, b1, b2, b3 = st.columns([0.9, 1, 1, 1])
    b0.markdown("**예시 고객 불러오기**")
    b1.button("🟢 안전형 고객", on_click=apply_preset, args=("안전형",), width="stretch")
    b2.button("🟡 주의형 고객", on_click=apply_preset, args=("주의형",), width="stretch")
    b3.button("🔴 고위험 고객", on_click=apply_preset, args=("고위험형",), width="stretch")

    # 첫 방문 시에는 '주의형' 고객 값으로 시작
    if "sim_trans_ct" not in st.session_state:
        apply_preset("주의형")

    left, right = st.columns([1.05, 1])

    with left:
        with st.container(border=True):
            st.markdown("**고객 정보 입력**")
            st.markdown("거래·잔액 정보")
            st.slider("연간 거래 건수 (건)", 10, 140, key="sim_trans_ct")
            st.slider("연간 거래 금액 ($)", 500, 12_000, step=100, key="sim_trans_amt")
            cc1, cc2 = st.columns(2)
            with cc1:
                st.slider("신용한도 ($)", 1_000, 35_000, step=100, key="sim_credit")
                st.slider("리볼빙 잔액 ($)", 0, 2_500, step=50, key="sim_revolving")
            with cc2:
                st.slider("거래건수 Q4/Q1 변화율", 0.0, 3.0, step=0.05, key="sim_ct_chng")
                st.slider("거래금액 Q4/Q1 변화율", 0.0, 3.0, step=0.05, key="sim_amt_chng")

            st.markdown("관계·활동 정보")
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.slider("보유 상품 수", 1, 6, key="sim_rel_count")
            with rc2:
                st.slider("12개월 비활성 개월", 0, 6, key="sim_inactive")
            with rc3:
                st.slider("12개월 연락 횟수", 0, 6, key="sim_contacts")

            show_demo = st.checkbox("인구통계·가입 정보도 직접 입력하기", key="sim_show_demo")
            if show_demo:
                d1, d2 = st.columns(2)
                with d1:
                    st.slider("나이", 26, 73, key="sim_age")
                    st.selectbox("성별", ["F", "M"], format_func=lambda x: "여성" if x == "F" else "남성", key="sim_gender")
                    st.selectbox("카드 등급", CARD_CATEGORIES, key="sim_card")
                    st.selectbox("학력", EDUCATION_LEVELS, key="sim_education")
                with d2:
                    st.slider("관계 유지 기간 (개월)", 13, 56, key="sim_months_book")
                    st.slider("부양가족 수", 0, 5, key="sim_dependents")
                    st.selectbox("결혼 상태", MARITAL_STATUSES, key="sim_marital")
                    st.selectbox("소득 구간", INCOME_CATEGORIES, key="sim_income")

    row = build_customer_row()
    prob = float(art["model"].predict_proba(row[NUM_FEATURES + CAT_FEATURES])[:, 1][0])
    if prob >= TIER_HIGH:
        tier, tier_color, badge = "고위험", RED, "badge-risk"
        tier_msg = "이탈 위험이 높습니다. 우선적으로 리텐션 오퍼를 제안하세요."
    elif prob >= TIER_WARN:
        tier, tier_color, badge = "주의", AMBER, "badge-warn"
        tier_msg = "이탈 신호가 보입니다. 거래 변화를 모니터링하며 오퍼를 검토하세요."
    else:
        tier, tier_color, badge = "안전", "#2E9E6B", "badge-safe"
        tier_msg = "현재는 유지 가능성이 높습니다. 정기적인 관계 관리로 충분합니다."

    annual_value = float(row["Total_Trans_Amt"].iloc[0]) * USD_KRW * INTERCHANGE_RATE + CARD_FEE[row["Card_Category"].iloc[0]]
    ltv = annual_value * LTV_YEARS
    expected_loss = prob * ltv

    with right:
        with st.container(border=True):
            st.markdown(
                f"""<div style="display:flex; justify-content:space-between; align-items:center;">
                <div><div class="prob-cap">이탈 확률</div>
                <div class="prob-num" style="color:{tier_color};">{prob * 100:.1f}%</div></div>
                <div><span class="badge {badge}">위험 등급: {tier}</span></div></div>
                <div class="bar-bg"><div class="bar-fill" style="width:{min(prob * 100, 100):.1f}%; background:{tier_color};"></div></div>
                <div style="font-size:0.86rem; color:#374151; margin-top:10px;">{tier_msg}</div>""",
                unsafe_allow_html=True,
            )
            st.write("")
            s1, s2, s3 = st.columns(3)
            kpi_card(s1, "예상 연간 기여이익", won_short(annual_value), "거래액×1.8% + 연회비", BLUE)
            kpi_card(s2, "고객 LTV (3년)", won_short(ltv), "연간 기여이익 × 3년", NAVY)
            kpi_card(s3, "기대 손실", won_short(expected_loss), "이탈확률 × 3년 LTV", RED)

        st.write("")
        with st.container(border=True):
            st.markdown("**왜 이런 결과가 나왔나요?**")
            risky, strong = explain_drivers(row, df)
            lines = []
            for f, ratio in risky:
                v = row[f].iloc[0]
                lines.append(
                    f"⚠️ **{FEATURE_KR[f]}** {EDA_FMT[f].format(v)} — 유지 평균 {EDA_FMT[f].format(df.loc[df['churn'] == 0, f].mean())} · "
                    f"이탈 평균 {EDA_FMT[f].format(df.loc[df['churn'] == 1, f].mean())}. {FEATURE_HINT.get(f, '')}"
                )
            for f, ratio in strong:
                v = row[f].iloc[0]
                lines.append(
                    f"✅ **{FEATURE_KR[f]}** {EDA_FMT[f].format(v)} — 유지 고객 평균에 가깝습니다."
                )
            if not lines:
                lines.append("주요 지표가 평균 근처에 있어 특별한 신호가 없습니다.")
            st.markdown("\n\n".join(lines[:4]))

    st.write("")
    st.markdown('<div class="section-title">맞춤 리텐션 오퍼 추천</div>', unsafe_allow_html=True)
    st.caption(
        "기대 방어가치 = 이탈확률 × (이탈확률 상대 감소율) × 3년 LTV, 순효과 = 기대 방어가치 − 오퍼 비용. "
        "비용과 유지 효과는 모두 가정치입니다."
    )
    offer_rows = []
    for o in OFFERS:
        defended = prob * o["uplift"] * ltv
        net = defended - o["cost"]
        roi = net / o["cost"] * 100 if o["cost"] else 0
        offer_rows.append({
            "오퍼": o["name"],
            "잘 맞는 고객": o["fit"],
            "비용": f"{o['cost']:,}원",
            "이탈확률 감소(가정)": f"-{o['uplift'] * 100:.0f}%",
            "기대 방어가치": f"{defended:,.0f}원",
            "순효과": f"{net:,.0f}원",
            "ROI": f"{roi:,.0f}%",
            "_net": net,
        })
    offer_df = pd.DataFrame(offer_rows).sort_values("_net", ascending=False).reset_index(drop=True)
    best_net = offer_df.loc[0, "_net"]
    best_name = offer_df.loc[0, "오퍼"]

    if best_net > 0:
        st.success(
            f"⭐ **추천 오퍼: {best_name}** — 기대 순효과 {best_net:,.0f}원 "
            f"(ROI {offer_df.loc[0, 'ROI']}, 비용 {offer_df.loc[0, '비용']})"
        )
    else:
        st.info("현재 입력 기준으로는 비용 대비 순효과가 양수인 오퍼가 없습니다. 저비용 모니터링(앱 알림·안내 문자)을 권장합니다.")

    show_df = offer_df.drop(columns=["_net"]).copy()
    show_df.insert(0, "추천", ["⭐" if (i == 0 and best_net > 0) else "" for i in range(len(show_df))])
    st.dataframe(show_df, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 탭 4: 예산 기반 캠페인 최적화 (ROI 플래너)
# ---------------------------------------------------------------------------
def optimize_campaign(df, budget, cost, uplift):
    """기대 순효과가 양수인 고객을 기대 방어가치 순으로 예산 한도까지 고른다."""
    scored = pd.DataFrame({
        "CLIENTNUM": df["CLIENTNUM"].values,
        "이탈확률": df["p"].values,
        "위험등급": df["tier"].values,
        "카드등급": df["Card_Category"].values,
        "연간거래금액": df["Total_Trans_Amt"].values,
        "연간기여이익": df["annual_value"].values,
        "3년LTV": df["ltv"].values,
        "연락횟수": df["Contacts_Count_12_mon"].values,
    })
    scored["기대방어가치"] = scored["이탈확률"] * uplift * scored["3년LTV"]
    scored["순효과"] = scored["기대방어가치"] - cost
    cand = scored[scored["순효과"] > 0].sort_values("기대방어가치", ascending=False)
    capacity = int(budget // cost)
    sel = cand.head(capacity).copy()

    n = len(sel)
    defended = float(sel["기대방어가치"].sum())
    saved_customers = float((sel["이탈확률"] * uplift).sum())
    spent = n * cost
    net_profit = defended - spent
    roi = net_profit / spent * 100 if spent > 0 else 0.0
    random_defended = float(n * (df["p"] * df["ltv"]).mean() * uplift)

    # 오퍼 매칭 (간단한 규칙)
    def pick_offer(r):
        if r["연락횟수"] >= 3:
            return "전담 상담원 배정"
        if r["연간거래금액"] <= 2200:
            return "캐시백 5% (3개월)"
        if r["이탈확률"] >= TIER_HIGH:
            return "연회비 면제 (1년)"
        return "포인트 2배 적립 (3개월)"

    if n > 0:
        sel["추천오퍼"] = sel.apply(pick_offer, axis=1)
    else:
        sel["추천오퍼"] = []

    return {
        "selected": sel,
        "candidate": cand,
        "n": n,
        "capacity": capacity,
        "defended": defended,
        "saved_customers": saved_customers,
        "spent": spent,
        "net_profit": net_profit,
        "roi": roi,
        "random_defended": random_defended,
        "lift": defended / random_defended if random_defended > 0 else 0,
        "budget": budget,
        "cost": cost,
        "uplift": uplift,
    }


def render_planner(df, art):
    st.markdown("### 💰 예산 기반 캠페인 최적화 (ROI 플래너)")
    st.caption("마케팅 예산과 캠페인 비용·유지율 가정을 조절하면, 어떤 고객을 우선 타깃으로 삼을 때 순이익이 가장 큰지 계산해 줍니다.")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            budget_man = st.slider("마케팅 예산 (만 원)", 1_000, 10_000, 5_000, step=500, key="roi_budget")
        with c2:
            cost = st.slider("고객 1명당 캠페인 비용 (원)", 5_000, 50_000, 20_000, step=1_000, key="roi_cost")
        with c3:
            uplift_pct = st.slider("예상 유지율 — 이탈확률 상대 감소 (가정)", 10, 50, 30, step=5, key="roi_uplift")
        st.markdown(
            '<div class="note">예: 예상 유지율 30% → 이탈확률 80%인 고객은 캠페인 후 이탈확률이 56%로 낮아진다고 가정(80% × (1−0.30)). '
            '고객당 비용 2만 원은 오퍼 제공·상담·발송 비용을 합친 평균값으로 가정한 것입니다.</div>',
            unsafe_allow_html=True,
        )

    budget = budget_man * 10_000
    uplift = uplift_pct / 100
    res = optimize_campaign(df, budget, cost, uplift)

    st.write("")
    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_card(k1, "우선 타깃 고객", f"{res['n']:,}명", f"전체의 {res['n'] / len(df) * 100:.1f}%", BLUE)
    kpi_card(k2, "구출 예상 고객", f"{res['saved_customers']:.1f}명", "Σ(이탈확률 × 유지율)", TEAL)
    kpi_card(k3, "방어한 기대 LTV", eok(res["defended"]), "구출로 지킨 3년 고객가치", NAVY)
    kpi_card(k4, "캠페인 비용", eok(res["spent"]), f"타깃 {res['n']:,}명 × {cost:,}원", AMBER)
    kpi_card(k5, "순이익 (ROI)", eok(res["net_profit"]), f"ROI {res['roi']:.0f}%", RED if res["net_profit"] < 0 else "#177A52")

    if res["n"] > 0 and res["n"] < res["capacity"]:
        st.info(
            f"예산의 {res['spent'] / budget * 100:.0f}%({res['spent'] / 1e8:.2f}억 원 / {budget / 1e8:.2f}억 원)만 사용했습니다. "
            "기대 순효과가 양수인 고객을 모두 포함한 결과이며, 남은 예산은 저비용 안내 캠페인이나 브랜드 마케팅에 쓰는 것이 좋습니다."
        )
    elif res["n"] == 0:
        st.warning("현재 조건에서는 기대 순효과가 양수인 고객이 없습니다. 비용을 낮추거나 유지율 가정을 조정해 보세요.")
    else:
        st.caption(f"예산 한도({res['capacity']:,}명)까지 위험도가 높은 고객부터 모두 배정했습니다.")

    st.write("")
    lcol, rcol = st.columns([1.35, 1])
    with lcol:
        st.markdown('<div class="section-title">타깃을 늘려 갈 때 누적 순이익</div>', unsafe_allow_html=True)
        cand = res["candidate"]
        cum_net = np.cumsum(cand["기대방어가치"].values - cost)
        x = np.arange(1, len(cand) + 1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=cum_net / 1e4, mode="lines", name="누적 순이익", line=dict(color=NAVY, width=3), fill="tozeroy", fillcolor="rgba(46,107,230,0.10)"))
        if res["n"] > 0:
            fig.add_vline(x=res["n"], line_dash="dash", line_color=RED)
            fig.add_trace(go.Scatter(x=[res["n"]], y=[res["net_profit"] / 1e4], mode="markers+text",
                                     text=[f"선택: {res['n']:,}명<br>순이익 {res['net_profit'] / 1e4:,.0f}만 원"],
                                     textposition="top left", textfont=dict(color=RED, size=12),
                                     marker=dict(color=RED, size=10), showlegend=False))
        fig.update_layout(xaxis=dict(title="우선 타깃 고객 수 (명)", range=[0, max(len(cand) * 1.15, 10)]),
                          yaxis=dict(title="누적 순이익 (만 원)", range=[0, max(cum_net.max() / 1e4 * 1.18, 10)]))
        style_fig(fig, height=340, title=None)
        st.plotly_chart(fig, config={"displayModeBar": False}, key="roi_cum")

    with rcol:
        st.markdown('<div class="section-title">모델 타깃 vs 무작위 타깃</div>', unsafe_allow_html=True)
        fig2 = go.Figure(
            go.Bar(
                x=["모델 기반 타깃", "무작위 타깃 (같은 인원)"],
                y=[res["defended"] / 1e8, res["random_defended"] / 1e8],
                marker_color=[NAVY, "#C3CDDB"],
                text=[f"{res['defended'] / 1e8:.2f}억 원", f"{res['random_defended'] / 1e8:.2f}억 원"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig2.update_layout(yaxis=dict(title="방어한 기대 LTV (억 원)", range=[0, max(res["defended"] / 1e8, 0.01) * 1.3]))
        style_fig(fig2, height=300, title=None, showlegend=False)
        st.plotly_chart(fig2, config={"displayModeBar": False}, key="roi_compare")
        st.markdown(
            f'<div class="insight">🎯 같은 인원을 타깃해도 모델 기반은 무작위 대비 <b>{res["lift"]:.1f}배</b>의 기대 방어가치를 만듭니다. '
            '한정된 예산일수록 "누구에게 먼저 연락할지"가 성과를 가릅니다.</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="section-title">우선 타깃 리스트 (상위 10명 미리보기)</div>', unsafe_allow_html=True)
    sel = res["selected"]
    if len(sel) > 0:
        preview = pd.DataFrame({
            "CLIENTNUM": sel["CLIENTNUM"].astype(str).values[:10],
            "이탈확률": [f"{v * 100:.1f}%" for v in sel["이탈확률"].values[:10]],
            "위험등급": sel["위험등급"].values[:10],
            "카드등급": sel["카드등급"].values[:10],
            "연간 거래금액($)": [f"{v:,.0f}" for v in sel["연간거래금액"].values[:10]],
            "3년 LTV(원)": [f"{v:,.0f}" for v in sel["3년LTV"].values[:10]],
            "기대 방어가치(원)": [f"{v:,.0f}" for v in sel["기대방어가치"].values[:10]],
            "추천 오퍼": sel["추천오퍼"].values[:10],
        })
        st.dataframe(preview, hide_index=True, width="stretch")

        download_df = pd.DataFrame({
            "CLIENTNUM": sel["CLIENTNUM"].values,
            "이탈확률(%)": (sel["이탈확률"].values * 100).round(1),
            "위험등급": sel["위험등급"].values,
            "카드등급": sel["카드등급"].values,
            "연간거래금액(USD)": sel["연간거래금액"].values,
            "연간기여이익(원)": sel["연간기여이익"].values.round(0),
            "LTV_3년(원)": sel["3년LTV"].values.round(0),
            "기대방어가치(원)": sel["기대방어가치"].values.round(0),
            "추천오퍼": sel["추천오퍼"].values,
        })
        csv_bytes = download_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            f"📥 타깃 리스트 CSV 다운로드 ({len(sel):,}명)",
            data=csv_bytes,
            file_name="retention_target_list.csv",
            mime="text/csv",
            type="primary",
        )
    else:
        st.caption("타깃으로 선정된 고객이 없습니다.")

    if st.toggle("민감도 분석: 예상 유지율 × 고객당 비용에 따른 순이익 (현재 예산 기준)", key="roi_sens"):
        u_vals = [10, 20, 30, 40, 50]
        c_vals = [10_000, 20_000, 30_000, 40_000]
        rows = []
        for uv in u_vals:
            row = {"예상 유지율": f"{uv}%"}
            for cv in c_vals:
                r = optimize_campaign(df, budget, cv, uv / 100)
                row[f"비용 {cv // 10_000}만 원"] = f"{r['net_profit'] / 1e4:,.0f}만 원"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("단위: 원화. 예산은 위에서 설정한 금액과 동일합니다.")


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="신용카드 이탈 예측 & 리텐션 대시보드",
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not login_gate():
        return

    art = train_models()
    df = art["df"]

    # 사이드바: 프로젝트 정보
    with st.sidebar:
        st.markdown("### 💳 리텐션 대시보드")
        st.caption("AI Business Challenge 2027\n부산대학교 경영학과 · 이종근 (202043274)")
        st.divider()
        st.markdown("**📁 데이터**")
        st.caption("Kaggle *Credit Card customers*\n10,127명 · 19개 변수 · 이탈률 16.1%")
        st.markdown("**🤖 최종 모델**")
        st.caption(
            f"{art['best_name']} · ROC-AUC {art['best_row']['ROC-AUC']:.3f}\n"
            f"정확도 {art['best_row']['정확도'] * 100:.1f}% · F1 {art['best_row']['F1 점수']:.3f}"
        )
        st.markdown("**⚙️ 주요 가정 (금액 환산)**")
        st.caption(
            "• 환율 1달러 = 1,350원\n"
            "• 카드사 수수료 수익률 1.8%\n"
            "• 연회비: Blue 0 / Silver 3만 / Gold 10만 / Platinum 30만 원\n"
            "• 연간 기여이익 = 거래액×1.8% + 연회비\n"
            "• 고객 LTV = 연간 기여이익 × 3년\n"
            "• 오퍼 비용·유지율은 화면의 가정치"
        )
        st.divider()
        if st.button("로그아웃", width="stretch"):
            st.session_state.logged_in = False
            st.rerun()

    # 히어로 배너
    st.markdown(
        """<div class="hero">
        <div class="hero-title">💳 신용카드 이탈 예측 &amp; 리텐션 대시보드</div>
        <p class="hero-sub">이탈 가능성이 높은 고객을 먼저 찾아, 한정된 마케팅 예산으로 최대의 유지 효과를 내는 의사결정 지원 도구</p>
        </div>""",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 경영 요약", "🔍 이탈 요인 분석", "🎯 개별 고객 예측", "💰 캠페인 ROI 플래너",
    ])
    with tab1:
        render_overview(df)
    with tab2:
        render_eda(df, art)
    with tab3:
        render_simulator(df, art)
    with tab4:
        render_planner(df, art)


if __name__ == "__main__":
    main()
