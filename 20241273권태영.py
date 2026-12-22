"""
삼성전자 다음 날 주가 상승/하락 예측해보기 (머신러닝 분류)
---------------------------------------------------
작성자 : 20241273 권태영
환경   : Python 3, scikit-learn, pandas, matplotlib, FinanceDataReader
 
[학습 목적]
  오늘까지의 주가·거래량 정보로 '내일 종가가 오늘보다 오를지(1) 내릴지(0)'를 예측하는 분류 모델을 만들어 보기
 
[방향성]
  1) 원시 주가로 기술적 지표(특징) 만들기
  2) 시간 순서를 지켜 학습/테스트 분리 (미래 데이터로 학습하지 않기)
  3) 기준선 → 로지스틱 회귀 → 결정 트리 → 랜덤 포레스트 순으로 비교
  4) 정확도뿐 아니라 혼동 행렬, 특징 중요도, 간단한 투자 시뮬레이션으로 결과 분석
 
실행 전 설치:  pip install finance-datareader scikit-learn pandas matplotlib
"""

import os
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 그래프 폰트설정
plt.rcParams["font.family"] = ["Malgun Gothic"]
plt.rcParams["axes.unicode_minus"] = False   # 마이너스 기호 깨짐 방지

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

SEED = 42
TICKER = '005930'  # 삼성전자 
START, END = "2015-01-01", "2025-12-31"
TEST_RATIO = 0.2  # 테스트 데이터 비율 / 마지막 20% 기간을 테스트로 사용
OUT = "results" # 결과 저장하는 폴더
os.makedirs(OUT, exist_ok=True)

#1. 삼성전자 데이터 불러오기
def load_data():
    import FinanceDataReader as fdr
    df = fdr.DataReader(TICKER, START, END)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = df[df["Volume"] > 0]      # 거래 정지일 없앰
    return df

#2. 특징 제작 - 모두 '오늘까지'의 정보만 사용
def rsi(close, period=14):
    diff = close.diff()
    up = diff.clip(lower=0).rolling(period).mean()
    down = (-diff.clip(upper=0)).rolling(period).mean()
    return 100 - 100 / (1 + up / down)


def make_features(df):
    d = df.copy()
    c = d["Close"]
    d["ret_1"] = c.pct_change(1)                          # 오늘 수익률
    d["ret_5"] = c.pct_change(5)                          # 최근 1주 수익률
    d["ret_20"] = c.pct_change(20)                        # 최근 1달 수익률
    d["ma5_gap"] = c / c.rolling(5).mean() - 1            # 5일 이동평균과의 차이
    d["ma20_gap"] = c / c.rolling(20).mean() - 1
    d["ma60_gap"] = c / c.rolling(60).mean() - 1
    d["volatility_20"] = d["ret_1"].rolling(20).std()     # 최근 변동성
    d["volume_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean()  # 거래량 급증 여부
    d["hl_range"] = (d["High"] - d["Low"]) / c            # 오늘 장중 변동폭
    d["rsi_14"] = rsi(c, 14)                              # 과매수/과매도 지표

    # 정답(Target): 내일 종가 > 오늘 종가 이면 1
    d["next_ret"] = c.shift(-1) / c - 1
    d["target"] = (d["next_ret"] > 0).astype(int)

    d = d.iloc[:-1]                # 마지막 날은 '내일'이 없기때문에 없음
    return d.dropna()


FEATURES = ["ret_1", "ret_5", "ret_20", "ma5_gap", "ma20_gap", "ma60_gap",
            "volatility_20", "volume_ratio", "hl_range", "rsi_14"]

# 그래프에 표시할 한글 이름
KOR = {"ret_1": "1일 수익률", "ret_5": "5일 수익률", "ret_20": "20일 수익률",
       "ma5_gap": "5일 이평 괴리", "ma20_gap": "20일 이평 괴리", "ma60_gap": "60일 이평 괴리",
       "volatility_20": "20일 변동성", "volume_ratio": "거래량 비율",
       "hl_range": "장중 변동폭", "rsi_14": "RSI(14)"}

#3. 평가 / 기록 도구
def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else pred
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba) if len(set(proba)) > 1 else 0.5,
    }, pred


def log_experiment(row, path=os.path.join(OUT, "experiments.csv")):
    """실험할 때마다 시간과 결과를 한 줄씩 누적 기록하기"""
    row = {"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), **row}
    pd.DataFrame([row]).to_csv(path, mode="a", index=False,
                               header=not os.path.exists(path),
                               encoding="utf-8-sig")


#4. 메인 코드
def main(df=None):
    if df is None:
        df = load_data()
    print(f"원본 데이터: {df.shape}, {df.index[0].date()} ~ {df.index[-1].date()}")

    data = make_features(df)

    # --- 시간 순서대로 분리 (섞지 X) ---
    split = int(len(data) * (1 - TEST_RATIO))
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, y_train = train[FEATURES], train["target"]
    X_test, y_test = test[FEATURES], test["target"]
    print(f"학습: {train.index[0].date()} ~ {train.index[-1].date()} ({len(train)}일)")
    print(f"테스트: {test.index[0].date()} ~ {test.index[-1].date()} ({len(test)}일)")
    print(f"학습 데이터 상승 비율: {y_train.mean():.3f}")

    # --- 그림 1: 주가 추이와 학습/테스트 구간 ---
    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df["Close"], color="gray")
    plt.axvline(test.index[0], color="red", linestyle="--", label="학습 | 테스트 경계")
    plt.title("삼성전자 종가 추이")
    plt.xlabel("날짜"); plt.ylabel("종가(원)"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUT}/01_price.png", dpi=120); plt.close()

    # --- 모델 정의 ---
    majority = int(y_train.mean() >= 0.5)

    class Baseline:                      # 항상 많이 나온 쪽으로만 찍는 기준선
        def fit(self, X, y): return self
        def predict(self, X): return np.full(len(X), majority)
        def predict_proba(self, X):
            p = np.full(len(X), float(majority))
            return np.c_[1 - p, p]

    tscv = TimeSeriesSplit(n_splits=5)   # 교차검증도 시간 순서를 지킨다

    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        param_grid={"n_estimators": [200],
                    "max_depth": [3, 5, 8],
                    "min_samples_leaf": [20, 50]},
        cv=tscv, scoring="accuracy")

    models = {
        "기준선": Baseline(),
        "로지스틱 회귀": make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=1000)),
        "결정 트리": DecisionTreeClassifier(max_depth=4, min_samples_leaf=30,
                                               random_state=SEED),
        "랜덤 포레스트": rf_search,
    }

    # --- 학습 & 평가 ---
    rows, preds = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        res, pred = evaluate(name, model, X_test, y_test)
        res["train_acc"] = accuracy_score(y_train, model.predict(X_train))
        rows.append(res); preds[name] = pred
        log_experiment({**res, "features": len(FEATURES), "test_ratio": TEST_RATIO})

    if hasattr(rf_search, "best_params_"):
        print("랜덤 포레스트 최적 하이퍼파라미터:", rf_search.best_params_)

    result = pd.DataFrame(rows).set_index("model").round(3)
    result = result[["train_acc", "accuracy", "precision", "recall", "f1", "roc_auc"]]
    result.index.name = "모델"
    result.columns = ["학습 정확도", "테스트 정확도", "정밀도", "재현율", "F1", "AUC"]
    result.to_csv(f"{OUT}/summary.csv", encoding="utf-8-sig")
    print("\n===== 테스트 결과 =====")
    print(result)

    # --- 그림 2: 모델별 정확도 ---
    ax = result[["학습 정확도", "테스트 정확도"]].plot(kind="bar", figsize=(8, 4))
    ax.axhline(0.5, color="gray", linestyle=":", label="50% (동전 던지기)")
    ax.set_ylim(0.3, 1.0); ax.set_title("모델별 학습 정확도 vs 테스트 정확도")
    ax.set_xlabel(""); ax.set_ylabel("정확도"); ax.legend()
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(f"{OUT}/02_accuracy.png", dpi=120); plt.close()

    # --- 그림 3: 혼동 행렬 ---
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, name in zip(axes, ["로지스틱 회귀", "결정 트리", "랜덤 포레스트"]):
        cm = confusion_matrix(y_test, preds[name])
        ConfusionMatrixDisplay(cm, display_labels=["하락", "상승"]).plot(ax=ax, colorbar=False)
        ax.set_title(name); ax.set_xlabel("예측값"); ax.set_ylabel("실제값")
    plt.tight_layout(); plt.savefig(f"{OUT}/03_confusion.png", dpi=120); plt.close()

    # --- 그림 4: 랜덤 포레스트 특징 중요도 ---
    best_rf = rf_search.best_estimator_
    imp = pd.Series(best_rf.feature_importances_, index=[KOR[f] for f in FEATURES]).sort_values()
    imp.plot(kind="barh", figsize=(7, 5), title="랜덤 포레스트 특징 중요도")
    plt.xlabel("중요도")
    plt.tight_layout(); plt.savefig(f"{OUT}/04_importance.png", dpi=120); plt.close()

    # --- 그림 5: 결정 트리 구조 (모델 구조 설명용) ---
    plt.figure(figsize=(20, 8))
    plot_tree(models["결정 트리"], feature_names=[KOR[f] for f in FEATURES],
              class_names=["하락", "상승"], filled=True, max_depth=3, fontsize=8)
    plt.title("결정 트리 구조 (위쪽 3단계)")
    plt.tight_layout(); plt.savefig(f"{OUT}/05_tree.png", dpi=120); plt.close()

    # --- 그림 6: 간단한 투자 시뮬레이션 ---
    # '상승'을 예측한 날만 보유했다고 가정 (수수료·세금 미반영)
    sim = pd.DataFrame({"계속 보유": (1 + test["next_ret"]).cumprod()}, index=test.index)
    for name in ["로지스틱 회귀", "랜덤 포레스트"]:
        sim[name] = (1 + test["next_ret"] * preds[name]).cumprod()
    sim.plot(figsize=(12, 4), title="테스트 기간 누적 수익 (수수료 미반영)")
    plt.xlabel("날짜"); plt.ylabel("1원 투자 시 가치"); plt.tight_layout()
    plt.savefig(f"{OUT}/06_backtest.png", dpi=120); plt.close()
    print("\n최종 누적 수익(1원 기준):")
    print(sim.iloc[-1].round(3))

    print(f"\n그림과 결과가 '{OUT}' 폴더에 저장되었습니다.")
    return result


if __name__ == "__main__":
    main()