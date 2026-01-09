import streamlit as st
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- アプリのタイトルと説明 ---
st.title('⚽ 簡易カイ二乗検定ツール')
st.write('ExcelまたはCSVファイルをアップロードすると、自動でカイ二乗検定と残差分析を行います。')

# --- 1. ファイルアップロード機能 ---
uploaded_file = st.file_uploader("ファイルをアップロードしてください", type=['csv', 'xlsx'])

if uploaded_file is not None:
    # ファイルの読み込み
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
            
        st.write("### 📂 アップロードされたデータ")
        st.dataframe(df)

        # --- 2. データの前処理 ---
        # 1列目を行ラベル（インデックス）に設定
        df.set_index(df.columns[0], inplace=True)
        
        # 数値データのみを抽出（文字が入っている列や合計行などを除外するための処理）
        data = df.apply(pd.to_numeric, errors='coerce')
        data = data.dropna(how='any') # 空白やエラーがある行を削除
        
        # 「合計」行/列がもし残っていたら削除（簡易的な対策）
        if '合計' in data.index:
            data = data.drop('合計', axis=0)
        if '合計' in data.columns:
            data = data.drop('合計', axis=1)

        st.write("### 📊 分析に使用するデータ（数値のみ抽出）")
        st.dataframe(data)

        # --- 3. カイ二乗検定の実行 ---
        chi2, p, dof, expected = stats.chi2_contingency(data)

        st.write("### 📝 検定結果")
        col1, col2, col3 = st.columns(3)
        col1.metric("カイ二乗値", f"{chi2:.2f}")
        col2.metric("自由度", f"{dof}")
        col3.metric("P値 (有意確率)", f"{p:.5g}")

        if p < 0.05:
            st.success("✅ **統計的に有意な差があります** (P < 0.05)")
            st.write("行（シュート位置）と列（結果）には関連性があります。")
        else:
            st.warning("⚠️ **有意な差は見られませんでした**")
            st.write("行と列は独立している（関係がない）可能性があります。")

        # --- 4. 残差分析とヒートマップ ---
        st.write("### 🔥 どこに偏りがあるか（標準化残差）")
        st.write("赤色 = 期待より多い（傾向が強い）、青色 = 期待より少ない")
        
        # 標準化残差の計算
        observed = data.values
        residuals = (observed - expected) / np.sqrt(expected)
        residuals_df = pd.DataFrame(residuals, index=data.index, columns=data.columns)

        # ヒートマップの描画
        fig, ax = plt.subplots(figsize=(10, 6))
        # 日本語文字化け対策（英語表記にしておくのが無難です）
        sns.heatmap(residuals_df, annot=True, cmap='coolwarm', center=0, fmt=".2f", ax=ax)
        ax.set_title('Standardized Residuals Heatmap')
        st.pyplot(fig)
        
        st.write("※ 数値の絶対値が **1.96** を超えると、統計的に有意な偏り（偶然ではない）と考えられます。")

    except Exception as e:
        st.error(f"エラーが発生しました: {e}")