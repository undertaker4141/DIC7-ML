# Linear Regression Demo using CRISP-DM

這是一個基於 Streamlit 開發的單一檔案應用程式 (`app.py`)，目的為利用 `scikit-learn` 帶領使用者走過一次完整的 **CRISP-DM (Cross-Industry Standard Process for Data Mining)** 流程，並展示線性回歸 (Linear Regression) 模型的訓練過程與評估指標。

## 功能特點 (Features)

本應用程式依循 CRISP-DM 將操作分為六大重點展開區塊：
1. **商業理解 (Business Understanding)**: 說明模型目標與成功標準。
2. **資料理解 (Data Understanding)**: 即時展示生成的數據預覽，並使用 Plotly 繪製視覺化的高品質原始數據散佈圖。
3. **資料準備 (Data Preparation)**: 執行 `train_test_split` 以切分資料集，並使用 `StandardScaler` 完成特徵標準化。
4. **建模 (Modeling)**: 使用 `LinearRegression` 訓練模型，並列出由模型估算出的 $a, b$ 與系統背後隱藏的真實參數比對圖表。
5. **評估 (Evaluation)**: 動態展示 MSE, RMSE, $R^2$ 評分指標與高品質的模型擬合視覺化折線圖。
6. **部署與預測 (Deployment)**: 提供一個即時互動的表單進行預測，並支援將處理器與訓練好的模型打包下載為 `.joblib` 格式使用。

此外，在 UI 側邊欄配置了彈性的「資料生成參數控制區」：
- 允許自訂樣本數 $n$ (100 - 1000)
- 可調控雜訊變異數 (Noise Variance)
- 提供變更隨機種子 (Seed) 或重製刷新參數的按鈕

## 環境依賴 (Prerequisites)

本專案運作需要的依賴套件已記錄在 `requirements.txt` 中：
- `streamlit`
- `numpy`
- `pandas`
- `plotly`
- `scikit-learn`
- `joblib`

安裝指令：
```bash
python -m pip install -r requirements.txt
```

## 執行與啟動 (How to Run)

由於在 Windows 環境中有時直接使用 `streamlit` 可能會遇到系統 Path 未將 Scripts 資料夾加入而無法辨識的問題，強烈建議直接透過 Python 模組指令啟動：

```bash
python -m streamlit run app.py
```

指令執行後，應用程式伺服器會在本地啟動，您的預設瀏覽器將自動開啟至 `http://localhost:8501`。
