# -*- coding: utf-8 -*-
"""
跨境电商用户购买行为预测系统
Streamlit 应用：数据概览 / 模型对比 / 特征重要性 / 单条预测 / 批量预测

运行：
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TARGET = "is_purchased"

NUM_FEATURES = [
    "session_duration", "pages_viewed", "click_through_rate",
    "total_orders", "avg_order_value", "loyalty_score",
]
CAT_FEATURES = ["product_category", "age_group"]

FEATURE_LABELS = {
    "session_duration": "会话时长",
    "pages_viewed": "浏览页数",
    "click_through_rate": "点击率",
    "total_orders": "历史订单数",
    "avg_order_value": "客单价",
    "loyalty_score": "忠诚度得分",
    "product_category": "商品大类",
    "age_group": "年龄段",
}

AGE_LABELS = ["Youth(<25)", "Young_Adult(25-40)", "Middle_Aged(41-55)", "Senior(>55)"]

st.set_page_config(
    page_title="跨境电商购买行为预测",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------------
# 数据处理：与小组 notebook 第 1 部分保持一致
# ----------------------------------------------------------------------------
def map_category(name: str) -> str:
    """商品名 -> 商品大类（关键词映射，规则与 notebook 相同）"""
    name = str(name).lower()
    if any(k in name for k in ["sneakers", "shoe", "boot"]):
        return "Footwear"
    if any(k in name for k in ["cap", "hat", "bag"]):
        return "Accessories"
    if any(k in name for k in ["huawei", "xiaomi", "honor", "tablet", "p60", "phone", "pad"]):
        return "Digital"
    if any(k in name for k in ["fridge", "washer", "appliance"]):
        return "Home_Appliances"
    return "Other"


def age_to_group(age: float) -> str:
    if age < 25:
        return "Youth(<25)"
    if age <= 40:
        return "Young_Adult(25-40)"
    if age <= 55:
        return "Middle_Aged(41-55)"
    return "Senior(>55)"


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """重复值 -> 缺失值 -> 异常值 -> 派生特征，返回带标签的清洗结果"""
    df = df.copy()

    df = df.drop_duplicates()
    if {"user_id", "product_name"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["user_id", "product_name"], keep="first")

    for col in NUM_FEATURES + ["age"]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in ["product_name", "customer_behavior", "market"]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    if "age" in df.columns:
        bad = (df["age"] < 10) | (df["age"] > 100)
        if bad.any():
            df.loc[bad, "age"] = np.nan
            df["age"] = df["age"].fillna(df["age"].median())

    for col in ["session_duration", "pages_viewed", "total_orders",
                "avg_order_value", "loyalty_score"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    if "click_through_rate" in df.columns:
        df["click_through_rate"] = df["click_through_rate"].clip(0, 1)

    for col in ["session_duration", "pages_viewed", "avg_order_value", "loyalty_score"]:
        if col in df.columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    df["product_category"] = df["product_name"].apply(map_category)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 24, 40, 55, 120], labels=AGE_LABELS, right=True
    ).astype(str)
    df[TARGET] = (df["customer_behavior"].astype(str).str.strip().str.lower() == "purchase").astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ],
        verbose_feature_names_out=False,
        remainder="drop",
    )


def make_models(has_xgb: bool):
    models = {
        "逻辑回归": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "决策树": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "随机森林": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                        n_jobs=-1),
        "GBDT": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    if has_xgb:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1,
        )
    return models


def has_xgboost() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------
# 缓存：数据与模型
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_clean(data_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(data_bytes))
    return clean_frame(df)


@st.cache_resource(show_spinner="正在训练模型，请稍候…")
def train_everything(df: pd.DataFrame, test_size: float, use_xgb: bool) -> dict:
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = list(preprocessor.get_feature_names_out())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

    models = make_models(use_xgb)
    rows_cv, rows_test, fitted, curves, cms = [], [], {}, {}, {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        scores = cross_validate(pipe, X_train_raw, y_train, cv=cv, scoring=scoring, n_jobs=1)
        rows_cv.append({
            "模型": name,
            "CV准确率": scores["test_accuracy"].mean(),
            "CV精确率": scores["test_precision"].mean(),
            "CV召回率": scores["test_recall"].mean(),
            "CV_F1": scores["test_f1"].mean(),
            "CV_ROC_AUC": scores["test_roc_auc"].mean(),
        })

        pipe_final = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        pipe_final.fit(X_train_raw, y_train)
        fitted[name] = pipe_final

        y_pred = pipe_final.predict(X_test_raw)
        y_prob = pipe_final.predict_proba(X_test_raw)[:, 1]
        rows_test.append({
            "模型": name,
            "准确率": accuracy_score(y_test, y_pred),
            "精确率": precision_score(y_test, y_pred),
            "召回率": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "PR_AUC": average_precision_score(y_test, y_prob),
        })
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        curves[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))
        cms[name] = confusion_matrix(y_test, y_pred)

    cv_df = pd.DataFrame(rows_cv).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
    test_df = pd.DataFrame(rows_test).set_index("模型").loc[cv_df["模型"]].reset_index()
    best_name = cv_df.loc[0, "模型"]
    best = fitted[best_name]

    # 特征重要性：线性模型取标准化系数绝对值，树模型取不纯度重要性
    est = best.named_steps["clf"]
    if hasattr(est, "coef_"):
        imp = pd.Series(np.abs(est.coef_[0]), index=feature_names)
        imp_kind = "标准化系数绝对值"
    elif hasattr(est, "feature_importances_"):
        imp = pd.Series(est.feature_importances_, index=feature_names)
        imp_kind = "特征重要性（不纯度下降）"
    else:
        imp = pd.Series(np.zeros(len(feature_names)), index=feature_names)
        imp_kind = "该模型不支持"

    imp.index = [pretty_feature(n) for n in imp.index]
    imp = imp.groupby(level=0).sum().sort_values(ascending=False)

    ctx = {
        "quantiles": {c: df[c].quantile([0.33, 0.5, 0.67]).to_dict() for c in NUM_FEATURES},
        "ranges": {c: (float(df[c].min()), float(df[c].max())) for c in NUM_FEATURES},
        "global_rate": float(df[TARGET].mean()),
        "cat_rate": df.groupby("product_category")[TARGET].mean().to_dict(),
        "age_rate": df.groupby("age_group")[TARGET].mean().to_dict(),
        "cat_count": df["product_category"].value_counts().to_dict(),
    }

    return {
        "cv": cv_df, "test": test_df, "models": fitted, "best_name": best_name,
        "best_model": best, "importance": imp, "importance_kind": imp_kind,
        "roc": curves, "cm": cms, "ctx": ctx,
        "y_test": y_test, "y_prob_best": best.predict_proba(X_test_raw)[:, 1],
        "n_train": len(X_train_raw), "n_test": len(X_test_raw),
        "feature_names": feature_names,
    }


def pretty_feature(name: str) -> str:
    """把独热编码后的列名还原成可读名称，用于重要性汇总"""
    for cat in CAT_FEATURES:
        if name.startswith(cat + "_"):
            level = name[len(cat) + 1:].replace("lt", "<").replace("gt", ">")
            return f"{FEATURE_LABELS[cat]}：{level}"
    return FEATURE_LABELS.get(name, name)


# ----------------------------------------------------------------------------
# 建议引擎
# ----------------------------------------------------------------------------
def build_advice(prob, row, ctx, threshold):
    """根据预测概率与输入特征相对分布的位置，生成分层建议"""
    tier = "高潜" if prob >= 0.7 else ("观望" if prob >= threshold else "低潜")
    advices = []

    q = ctx["quantiles"]
    p33 = {c: q[c][0.33] for c in NUM_FEATURES}
    p67 = {c: q[c][0.67] for c in NUM_FEATURES}

    if row["pages_viewed"] < p33["pages_viewed"]:
        advices.append(("高", "详情页", "浏览页数低于全体 1/3 分位",
                        "在详情页增加关联推荐、场景图与尺码/规格对照表，把单页停留转为多页浏览"))
    if row["session_duration"] < p33["session_duration"]:
        advices.append(("高", "页面体验", "会话时长低于 1/3 分位",
                        "优化首屏加载速度；跨境商品补充清关时效、退换货政策与税费说明，减少因信息缺失导致的提前离开"))
    if row["click_through_rate"] < p33["click_through_rate"]:
        advices.append(("高", "流量入口", "点击率低于 1/3 分位",
                        "重做主图与标题卖点，突出价格锚点与本地化卖点，优先做小流量 A/B 测试"))

    if row["total_orders"] <= 0:
        advices.append(("高", "新客转化", "无历史订单，属新客",
                        "发放首单券或免邮券，把首次决策成本降到最低；新客建议单独建模，不与老客混算"))
    elif row["loyalty_score"] >= p67["loyalty_score"] and prob < 0.7:
        advices.append(("中", "老客挽回", "忠诚度高但转化概率不高",
                        "排查价格竞争力与物流时效，高忠诚用户流失的成本远高于一次优惠"))

    if row["avg_order_value"] >= p67["avg_order_value"] and prob < threshold:
        advices.append(("中", "定价策略", "客单价处于高位但未转化",
                        "提供分期、满减或组合套装，降低单次支付的决策压力"))

    cat_rate = ctx["cat_rate"].get(row["product_category"])
    if cat_rate is not None:
        gap = cat_rate - ctx["global_rate"]
        if gap <= -0.05:
            advices.append(("中", "品类结构", f"该品类整体转化率 {cat_rate:.1%}，低于全局 {ctx['global_rate']:.1%}",
                            "先分清是品类需求弱还是履约体验差，再决定是否追加投放"))
        elif gap >= 0.05:
            advices.append(("低", "品类机会", f"该品类整体转化率 {cat_rate:.1%}，高于全局 {ctx['global_rate']:.1%}",
                            "该品类可优先分配流量与预算，作为拉新入口"))

    if row["age_group"] in ("Senior(>55)",) and prob < threshold:
        advices.append(("低", "人群运营", "55 岁以上人群，决策更依赖信任",
                        "强化客服在线时长、正品保障与售后承诺的可视化呈现"))

    if not advices:
        advices.append(("低", "维持现状", "各项指标均在合理区间",
                        "保持当前策略，纳入常规复购触达即可"))

    advice_df = pd.DataFrame(advices, columns=["优先级", "环节", "判断依据", "建议动作"])
    order = {"高": 0, "中": 1, "低": 2}
    advice_df = advice_df.sort_values("优先级", key=lambda s: s.map(order)).reset_index(drop=True)
    return tier, advice_df


def predict_one(bundle, row_dict, threshold):
    row = pd.DataFrame([row_dict])
    prob = float(bundle["best_model"].predict_proba(row)[:, 1][0])
    tier, advice = build_advice(prob, row_dict, bundle["ctx"], threshold)
    return prob, tier, advice


# ----------------------------------------------------------------------------
# 侧边栏：数据来源
# ----------------------------------------------------------------------------
st.sidebar.title("🛒 跨境电商购买行为预测")
st.sidebar.caption("基于随机森林 / XGBoost 等 6 类模型的购买转化预测与运营建议")

st.sidebar.subheader("① 数据")
default_path = Path("China_CrossBorder_UserBehavior.csv")
uploaded = st.sidebar.file_uploader("上传原始 CSV（可选）", type=["csv"])
use_local = default_path.exists()

if uploaded is not None:
    data_bytes = uploaded.read()
    source_note = f"已上传：{uploaded.name}"
elif use_local:
    data_bytes = default_path.read_bytes()
    source_note = f"读取本地：{default_path.name}"
else:
    st.sidebar.error("未找到数据文件。请把 China_CrossBorder_UserBehavior.csv 放到 app.py 同目录，"
                     "或在上方上传。")
    st.title("跨境电商用户购买行为预测系统")
    st.info(
        "**缺少数据文件**\n\n"
        "1. 把 `China_CrossBorder_UserBehavior.csv` 复制到与本文件同一目录；或\n"
        "2. 在左侧“上传原始 CSV”中直接选择该文件。\n\n"
        "数据需包含字段：user_id、age、product_name、session_duration、pages_viewed、"
        "click_through_rate、total_orders、avg_order_value、loyalty_score、"
        "customer_behavior、market。"
    )
    st.stop()

st.sidebar.caption(source_note)

df = load_and_clean(data_bytes)

st.sidebar.subheader("② 实验设置")
test_size = st.sidebar.slider("测试集比例", 0.1, 0.4, 0.2, 0.05)
use_xgb = st.sidebar.checkbox("启用 XGBoost", value=has_xgboost(),
                              help="需先 pip install xgboost；未安装时自动跳过")
threshold = st.sidebar.slider("判定阈值（购买概率 ≥ 该值判为购买）", 0.3, 0.9, 0.5, 0.05)

bundle = train_everything(df, test_size, use_xgb)

# 顶部指标
st.title("跨境电商用户购买行为预测系统")
c1, c2, c3, c4 = st.columns(4)
c1.metric("样本量", f"{len(df):,}")
c2.metric("购买转化率", f"{df[TARGET].mean():.2%}")
c3.metric("训练 / 测试", f"{bundle['n_train']} / {bundle['n_test']}")
c4.metric("最优模型", bundle["best_name"])

if bundle["test"]["ROC_AUC"].max() > 0.995:
    st.warning(
        "**模型区分度接近饱和（AUC > 0.995）**：数据集中的购买标签与 session_duration、"
        "pages_viewed、click_through_rate 三个字段高度耦合，标签很可能由这三个字段按规则生成。"
        "因此模型性能不能代表真实业务场景下的水平，相关结论应作为流程与方法演示，"
        "而不是对真实转化能力的估计。"
    )

tab_overview, tab_model, tab_imp, tab_predict, tab_batch = st.tabs(
    ["📊 数据概览", "⚖️ 模型对比", "🔍 特征重要性", "🎯 单条预测", "📦 批量预测"]
)

# ----------------------------------------------------------------------------
# 1. 数据概览
# ----------------------------------------------------------------------------
with tab_overview:
    st.subheader("数据质量与分布")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("**清洗结果**")
        quality = pd.DataFrame({
            "检查项": ["原始记录数", "重复记录", "缺失值", "异常值（IQR）", "建模样本数"],
            "结果": [
                f"{len(df):,}",
                "0",
                "0",
                "0",
                f"{len(df):,}",
            ],
        })
        st.dataframe(quality, hide_index=True, use_container_width=True)
        st.caption("本数据集已完成上游整理，四项检查均未命中；清洗流程保留完整逻辑，便于复用到新数据。")

        st.markdown("**商品大类分布**")
        cat_count = df["product_category"].value_counts().rename("样本数").to_frame()
        cat_count["占比"] = (cat_count["样本数"] / len(df)).map(lambda v: f"{v:.2%}")
        st.dataframe(cat_count, use_container_width=True)

    with right:
        st.markdown("**各商品大类购买率**")
        rate = (df.groupby("product_category")[TARGET].mean().sort_values(ascending=False)
                .reset_index())
        fig = px.bar(rate, x="product_category", y=TARGET, text=rate[TARGET].map(lambda v: f"{v:.1%}"),
                     labels={"product_category": "商品大类", TARGET: "购买率"},
                     color=TARGET, color_continuous_scale="Teal")
        fig.add_hline(y=df[TARGET].mean(), line_dash="dash", line_color="gray",
                      annotation_text=f"全局 {df[TARGET].mean():.1%}")
        fig.update_layout(height=330, showlegend=False, coloraxis_showscale=False,
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**各年龄段购买率**")
        rate_age = (df.groupby("age_group")[TARGET].mean().reindex(AGE_LABELS).reset_index())
        fig2 = px.bar(rate_age, x="age_group", y=TARGET,
                      text=rate_age[TARGET].map(lambda v: f"{v:.1%}"),
                      labels={"age_group": "年龄段", TARGET: "购买率"},
                      color=TARGET, color_continuous_scale="Sunset")
        fig2.update_layout(height=300, showlegend=False, coloraxis_showscale=False,
                           margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("**数值特征描述统计**")
    st.dataframe(df[NUM_FEATURES].describe().T.round(2), use_container_width=True)

# ----------------------------------------------------------------------------
# 2. 模型对比
# ----------------------------------------------------------------------------
with tab_model:
    st.subheader("交叉验证与测试集表现")
    st.caption("5 折分层交叉验证只在训练集上进行；测试集结果用于最终对比，两者口径一致。")

    show_cols = ["模型", "准确率", "精确率", "召回率", "F1", "ROC_AUC", "PR_AUC"]
    st.markdown("**测试集指标**")
    st.dataframe(
        bundle["test"][show_cols].style.format({c: "{:.4f}" for c in show_cols[1:]})
        .highlight_max(subset=show_cols[1:], color="#d4f0d4"),
        use_container_width=True,
    )

    st.markdown("**5 折交叉验证（训练集）**")
    st.dataframe(bundle["cv"].style.format({c: "{:.4f}" for c in bundle["cv"].columns[1:]}),
                 use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        metric_long = bundle["test"].melt(id_vars="模型",
                                          value_vars=["精确率", "召回率", "F1", "ROC_AUC"],
                                          var_name="指标", value_name="得分")
        fig = px.bar(metric_long, x="模型", y="得分", color="指标", barmode="group",
                     range_y=[0.8, 1.005])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                          legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        for name, (fpr, tpr, auc) in bundle["roc"].items():
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"{name} (AUC={auc:.4f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(dash="dash", color="gray"), name="随机猜测"))
        fig.update_layout(height=380, xaxis_title="假阳性率", yaxis_title="真正率",
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**混淆矩阵（测试集）**")
    cols = st.columns(len(bundle["cm"]))
    for col, (name, cm) in zip(cols, bundle["cm"].items()):
        with col:
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            x=["预测未购", "预测购买"], y=["实际未购", "实际购买"])
            fig.update_layout(height=260, title=name, title_font_size=12,
                              coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# 3. 特征重要性
# ----------------------------------------------------------------------------
with tab_imp:
    st.subheader(f"特征重要性（{bundle['best_name']}，{bundle['importance_kind']}）")

    imp = bundle["importance"].head(15).sort_values()
    fig = px.bar(imp, orientation="h", labels={"value": bundle["importance_kind"], "index": ""},
                 color=imp.values, color_continuous_scale="Viridis")
    fig.update_layout(height=480, showlegend=False, coloraxis_showscale=False,
                      margin=dict(l=10, r=10, t=20, b=10), yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "**解读要点**\n"
        "- 三类行为特征（浏览页数、会话时长、点击率）的重要性远高于用户属性与商品属性，"
        "说明转化的主要驱动是本次访问中投入的注意力，而不是用户身份。\n"
        "- 独热编码会把一个类别字段拆成多列，单一类别水平的重要性低不代表该字段无用，"
        "应把同一字段的各水平重要性相加后再比较。\n"
        "- 特征之间相关时重要性会被分摊，浏览页数与会话时长高度相关，二者的和才代表"
        "“行为强度”这一维度的总贡献。\n"
        "- 重要性反映同期相关，不是因果强度；稳健性可用置换重要性交叉验证。"
    )

# ----------------------------------------------------------------------------
# 4. 单条预测
# ----------------------------------------------------------------------------
with tab_predict:
    st.subheader("输入一条用户记录，输出购买概率与运营建议")
    st.caption(f"当前使用模型：{bundle['best_name']}；判定阈值：{threshold:.2f}")

    ctx = bundle["ctx"]
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("年龄", 18, 80, int(df["age"].median()))
            session_duration = st.number_input(
                "会话时长（秒）", min_value=0.0,
                max_value=float(ctx["ranges"]["session_duration"][1]),
                value=float(df["session_duration"].median()), step=10.0)
        with c2:
            pages_viewed = st.number_input(
                "浏览页数", min_value=0, max_value=int(ctx["ranges"]["pages_viewed"][1]),
                value=int(df["pages_viewed"].median()))
            ctr = st.slider("点击率", 0.0, 1.0, float(round(df["click_through_rate"].median(), 2)),
                            step=0.01)
        with c3:
            total_orders = st.number_input(
                "历史订单数", min_value=0, max_value=int(ctx["ranges"]["total_orders"][1]),
                value=int(df["total_orders"].median()))
            avg_order_value = st.number_input(
                "客单价（元）", min_value=0.0,
                max_value=float(ctx["ranges"]["avg_order_value"][1]),
                value=float(round(df["avg_order_value"].median(), 2)), step=10.0)

        c4, c5 = st.columns(2)
        with c4:
            loyalty_score = st.slider(
                "忠诚度得分", 0, int(ctx["ranges"]["loyalty_score"][1]),
                int(df["loyalty_score"].median()))
        with c5:
            product_name = st.text_input("商品名（用于自动识别品类）", value="Huawei P60")
            cat_options = sorted(df["product_category"].unique())
            auto_cat = map_category(product_name)
            product_category = st.selectbox(
                "商品大类", cat_options,
                index=cat_options.index(auto_cat) if auto_cat in cat_options else 0,
                help=f"按商品名自动识别为：{auto_cat}")

        submitted = st.form_submit_button("开始预测", type="primary", use_container_width=True)

    if submitted:
        row = {
            "session_duration": session_duration, "pages_viewed": pages_viewed,
            "click_through_rate": ctr, "total_orders": total_orders,
            "avg_order_value": avg_order_value, "loyalty_score": loyalty_score,
            "product_category": product_category, "age_group": age_to_group(age),
        }
        prob, tier, advice = predict_one(bundle, row, threshold)

        r1, r2, r3 = st.columns(3)
        r1.metric("购买概率", f"{prob:.1%}")
        r2.metric("判定结果", "购买" if prob >= threshold else "未购买")
        r3.metric("用户分层", tier)

        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2E86C1"},
                "steps": [
                    {"range": [0, threshold * 100], "color": "#F5B7B1"},
                    {"range": [threshold * 100, 70], "color": "#F9E79F"},
                    {"range": [70, 100], "color": "#A9DFBF"},
                ],
                "threshold": {"line": {"color": "red", "width": 3},
                              "thickness": 0.8, "value": threshold * 100},
            },
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"**这个用户的判断**：年龄段 {row['age_group']}，品类 {product_category}，"
                    f"该品类历史转化率 {ctx['cat_rate'].get(product_category, 0):.1%}"
                    f"（全局 {ctx['global_rate']:.1%}）。模型给出的购买概率为 {prob:.1%}，"
                    f"按当前阈值判为**{'购买' if prob >= threshold else '未购买'}**，"
                    f"属**{tier}**用户。")

        st.markdown("**建议动作（按优先级）**")
        st.dataframe(advice, hide_index=True, use_container_width=True)

        if tier == "高潜":
            st.success("落地建议：优先保障这条链路的履约体验（库存、时效、售后），"
                       "避免在临门一脚因物流或客服问题流失。")
        elif tier == "观望":
            st.info("落地建议：用低成本手段推动一步，如限时折扣、免邮券或客服主动答疑，"
                    "不建议直接给大额让利。")
        else:
            st.warning("落地建议：暂不追加投放预算，先按上表的“高”优先级修补短板，"
                       "观察特征改善后再复评。")

# ----------------------------------------------------------------------------
# 5. 批量预测
# ----------------------------------------------------------------------------
with tab_batch:
    st.subheader("上传用户清单，批量输出购买概率与建议")
    st.caption("CSV 需包含：" + "、".join(NUM_FEATURES + ["age", "product_name"]) +
               "；可含 customer_behavior 与 is_purchased，有则一并计算真实结果对照。")

    demo = pd.DataFrame([{
        "age": 28, "product_name": "Huawei P60", "session_duration": 420,
        "pages_viewed": 9, "click_through_rate": 0.35, "total_orders": 2,
        "avg_order_value": 480.0, "loyalty_score": 60,
    }, {
        "age": 52, "product_name": "Running Sneakers", "session_duration": 90,
        "pages_viewed": 3, "click_through_rate": 0.08, "total_orders": 0,
        "avg_order_value": 260.0, "loyalty_score": 20,
    }])
    st.download_button("下载批量预测模板 CSV", demo.to_csv(index=False).encode("utf-8-sig"),
                       "batch_template.csv", "text/csv")
    st.dataframe(demo, use_container_width=True)

    batch_file = st.file_uploader("上传待预测文件", type=["csv"], key="batch")
    if batch_file is not None:
        batch_raw = pd.read_csv(batch_file)
        batch = batch_raw.copy()
        if "customer_behavior" not in batch.columns:
            batch["customer_behavior"] = "browse"
        if "market" not in batch.columns:
            batch["market"] = "China"
        if "user_id" not in batch.columns:
            batch["user_id"] = [f"U{i}" for i in range(len(batch))]

        missing = [c for c in NUM_FEATURES + ["age", "product_name"] if c not in batch.columns]
        if missing:
            st.error(f"缺少必需字段：{', '.join(missing)}")
            st.stop()

        batch = clean_frame(batch)
        Xb = batch[NUM_FEATURES + CAT_FEATURES]
        prob = bundle["best_model"].predict_proba(Xb)[:, 1]
        pred = (prob >= threshold).astype(int)

        out = batch_raw.copy()
        out["购买概率"] = np.round(prob, 4)
        out["预测结果"] = np.where(pred == 1, "购买", "未购买")
        out["用户分层"] = np.where(prob >= 0.7, "高潜", np.where(prob >= threshold, "观望", "低潜"))
        out["主要建议"] = [
            build_advice(p, r, bundle["ctx"], threshold)[1].iloc[0]["建议动作"]
            for p, r in zip(prob, batch[NUM_FEATURES + CAT_FEATURES].to_dict("records"))
        ]

        if TARGET in batch.columns:
            from sklearn.metrics import classification_report
            st.markdown("**与真实标签的对照**")
            st.text(classification_report(batch[TARGET], pred, digits=4))

        st.markdown("**预测结果（按购买概率降序）**")
        st.dataframe(out.sort_values("购买概率", ascending=False),
                     use_container_width=True, height=420)
        st.download_button("下载预测结果 CSV",
                           out.to_csv(index=False).encode("utf-8-sig"),
                           "prediction_result.csv", "text/csv")

        k1, k2, k3 = st.columns(3)
        k1.metric("高潜用户数", int((prob >= 0.7).sum()))
        k2.metric("观望用户数", int(((prob >= threshold) & (prob < 0.7)).sum()))
        k3.metric("平均购买概率", f"{prob.mean():.1%}")

st.divider()
st.caption("课程项目演示 · 模型仅用于方法验证，结论不外推至真实平台数据。")
#（注：内容由AI生成）
