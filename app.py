import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import io

# ----------------------------------------------------
# 頁面基本設定
# ----------------------------------------------------
st.set_page_config(page_title="線性回歸展示 (CRISP-DM)", layout="wide")
st.title("📈 線性回歸模型展示 (CRISP-DM 流程)")
st.markdown("本應用程式展示如何遵循 CRISP-DM 流程，透過 scikit-learn 建立並評估線性回歸模型。")

# ----------------------------------------------------
# 側邊欄控制項與資料生成
# ----------------------------------------------------
st.sidebar.header("⚙️ 數據生成控制項")

n_samples = st.sidebar.slider("樣本數 (n)", min_value=100, max_value=1000, value=300, step=10)
noise_variance = st.sidebar.slider("雜訊變異數 (Noise Variance)", min_value=0, max_value=1000, value=100, step=10)
seed = st.sidebar.number_input("隨機種子 (Seed)", min_value=0, max_value=9999, value=42, step=1)

st.sidebar.divider()

# 按鈕：重新生成數據 (清除快取以刷新 a, b 參數)
if st.sidebar.button("🔄 重新生成數據 (刷新神祕參數)"):
    st.cache_data.clear()

@st.cache_data
def generate_data(n_samples, noise_variance, seed_val):
    """
    生成具有隨機 a 和 b 的線性回歸模擬資料
    使用 @st.cache_data 優化效能，當參數不變時不需重新計算
    """
    rng = np.random.default_rng(seed_val)
    
    # 隨機產生真實的 a (斜率) 與 b (截距)
    true_a = rng.uniform(2.0, 10.0)
    true_b = rng.uniform(-50.0, 50.0)
    
    # 生成特徵 X (範圍 0 到 100)
    X = rng.uniform(0, 100, size=(n_samples, 1))
    
    # 生成目標 Y = a * X + b + noise
    noise = rng.normal(0, np.sqrt(noise_variance), size=(n_samples, 1)) if noise_variance > 0 else 0
    y = true_a * X + true_b + noise
    
    return X, y, true_a, true_b

# 取得生成的資料
X, y, true_a, true_b = generate_data(n_samples, noise_variance, seed)

# ----------------------------------------------------
# CRISP-DM 流程 (六大步驟)
# ----------------------------------------------------

# 1. 商業理解 (Business Understanding)
st.header("1. 商業理解 (Business Understanding)")
with st.expander("查看細節 (Click to expand)", expanded=True):
    st.write("""
    **商業目標**：我們的目標是從觀察數據中，尋找出輸入特徵 $x$ 與輸出目標 $y$ 之間的潛在線性關係。  
    **成功標準**：建立一個線性回歸模型，使其能精確地學習到隱藏在數據背後真實的影響因子（即斜率與截距），並能即時針對全新的輸入進行精準的預測。
    """)

# 2. 資料理解 (Data Understanding)
st.header("2. 資料理解 (Data Understanding)")
with st.expander("查看細節 (Click to expand)", expanded=False):
    st.write(f"目前生成的數據共有 `{n_samples}` 筆樣本。以下是數據的前五筆預覽：")
    df = pd.DataFrame({"特徵 X": X.flatten(), "目標 Y": y.flatten()})
    st.dataframe(df.head(), use_container_width=True)
    
    # 繪製原始數據散佈圖
    fig_raw = px.scatter(
        df, x="特徵 X", y="目標 Y", 
        title="原始數據散佈圖", 
        opacity=0.7, 
        color_discrete_sequence=['#636EFA']
    )
    fig_raw.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_raw, use_container_width=True)

# 3. 資料準備 (Data Preparation)
st.header("3. 資料準備 (Data Preparation)")
with st.expander("查看細節 (Click to expand)", expanded=False):
    st.write("""
    在資料準備的階段，為了建立標準評估與改善模型收斂，我們將執行以下操作：
    - 使用 `train_test_split` 將數據以 **80/20** 的比例拆分為訓練集與測試集。
    - 使用 `StandardScaler` 將特徵進行標準化轉換 ($z = \frac{x - u}{s}$)。
    """)
    
    # 資料切割
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    
    # 特徵標準化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    st.write(f"- 🏆 **訓練集樣本數**：`{X_train.shape[0]}`")
    st.write(f"- 🧪 **測試集樣本數**：`{X_test.shape[0]}`")
    st.info("💡 註：在單一變數簡單線性回歸中，標準化並非絕對必要，但在多變量或含正規化項的模型中，這是一個良好的最佳實踐 (Best Practice)。")

# 4. 建模 (Modeling)
st.header("4. 建模 (Modeling)")
with st.expander("查看細節 (Click to expand)", expanded=False):
    st.write("我們採用 `sklearn.linear_model.LinearRegression` 進行建模。模型將最小化「均方誤差 (MSE)」以擬合最佳的直線參數。")
    
    # 建立與訓練模型
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # 解析模型參數 (把 StandardScaler 的影響推算回原始尺度來與 Ground Truth 比較)
    w_model = model.coef_[0][0]
    b_model = model.intercept_[0]
    
    # 推算原始空間下的 a 與 b
    est_a = w_model / scaler.scale_[0]
    est_b = b_model - (w_model * scaler.mean_[0] / scaler.scale_[0])
    
    st.write("### 🧮 參數對比表")
    st.write("檢驗模型是否成功找回了我們生成資料時所設定的神秘真實參數。")
    param_df = pd.DataFrame({
        "參數": ["斜率 (a)", "截距 (b)"],
        "真實值 (Ground Truth)": [true_a, true_b],
        "估算值 (Estimated)": [est_a, est_b]
    })
    
    st.dataframe(param_df.style.format({"真實值 (Ground Truth)": "{:.4f}", "估算值 (Estimated)": "{:.4f}"}), use_container_width=True)

# 5. 評估 (Evaluation)
st.header("5. 評估 (Evaluation)")
with st.expander("查看細節 (Click to expand)", expanded=False):
    # 進行測試集預測
    y_pred_test = model.predict(X_test_scaled)
    
    # 指標計算
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred_test)
    
    st.write("### 📊 測試集模型效能")
    cols = st.columns(3)
    cols[0].metric(label="Mean Squared Error (MSE)", value=f"{mse:.2f}")
    cols[1].metric(label="Root Mean Squared Error (RMSE)", value=f"{rmse:.2f}")
    cols[2].metric(label="R-squared ($R^2$)", value=f"{r2:.4f}")
    
    # 繪製真實測試值 vs 預測擬合線的圖表
    fig_eval = go.Figure()
    
    # 加上測試集的散佈圖
    fig_eval.add_trace(go.Scatter(
        x=X_test.flatten(), y=y_test.flatten(), 
        mode='markers', name='測試集實際點', 
        marker=dict(color='#00CC96', opacity=0.6)
    ))
                                  
    # 生成一系列 X 以繪製平滑回歸線
    x_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    x_range_scaled = scaler.transform(x_range)
    y_range_pred = model.predict(x_range_scaled)
    
    # 繪製擬合線
    fig_eval.add_trace(go.Scatter(
        x=x_range.flatten(), y=y_range_pred.flatten(), 
        mode='lines', name='模型擬合線', 
        line=dict(color='#EF553B', width=3)
    ))
    
    fig_eval.update_layout(
        title="預測擬合結果視覺化", 
        xaxis_title="特徵 X", 
        yaxis_title="目標 Y",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_eval, use_container_width=True)

# 6. 部署與預測 (Deployment)
st.header("6. 部署與預測 (Deployment)")
with st.expander("查看細節 (Click to expand)", expanded=True):
    st.markdown("### 🔮 進行即時預測")
    user_x = st.number_input("請輸入一個新的特徵 $X$ 值來預測 $Y$:", value=50.0, step=1.0)
    
    if st.button("🚀 預測"):
        # 進行轉換與預測
        user_x_scaled = scaler.transform([[user_x]])
        user_y_pred = model.predict(user_x_scaled)[0][0]
        st.success(f"**預測結果**：當輸入 $X = {user_x}$ 時，模型預估的 $Y = {user_y_pred:.4f}$")
    
    st.divider()
    st.markdown("### 💾 匯出模型 (Model Export)")
    st.write("您可以將資料處理器 (`StandardScaler`) 與模型 (`LinearRegression`) 綁定在一起下載，未來可部署於生產環境進行預測。")
    
    # 準備下載檔案 (In-memory)
    model_bundle = {
        'scaler': scaler,
        'model': model
    }
    buffer = io.BytesIO()
    joblib.dump(model_bundle, buffer)
    buffer.seek(0)
    
    st.download_button(
        label="📥 下載模型 Bundle (joblib 格式)",
        data=buffer,
        file_name="linear_regression_bundle.joblib",
        mime="application/octet-stream"
    )
