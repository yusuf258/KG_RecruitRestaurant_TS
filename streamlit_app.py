import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import warnings
from datetime import datetime

st.set_page_config(page_title="Recruit Restaurant Visitor Forecasting", layout="wide")



# ── KagglePro: Competition Banner

st.html(

    """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">

    🏆 <a href="https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting" target="_blank" style="color:#4fc3f7;text-decoration:none;">Recruit Restaurant Visitor Forecasting</a>

    &nbsp;|&nbsp; 📊 Time Series Regression

    &nbsp;|&nbsp; Metric: <b>RMSLE</b>

    </div>"""

)

def resolve_path(filename):
    """
    Finds the file in various possible locations for local and Hugging Face flexibility.
    """
    # Locations to check
    search_dirs = [
        os.path.join(os.getcwd(), 'models'),      # Local root execution
        os.path.join(os.getcwd(), 'src'),         # Root execution, files in src
        os.path.dirname(__file__),                # Same directory as script (HF typical)
        os.path.join(os.path.dirname(__file__), 'models'), # Local src execution
        os.getcwd()                               # Current working directory
    ]
    
    for directory in search_dirs:
        full_path = os.path.join(directory, filename)
        if os.path.exists(full_path):
            return full_path
    return None

@st.cache_resource
def load_resources():
    model_path = resolve_path('best_model.pkl')
    encoder_path = resolve_path('store_encoder.pkl')
    
    model = joblib.load(model_path) if model_path else None
    encoder = joblib.load(encoder_path) if encoder_path else None
            
    return model, encoder

model, encoder = load_resources()

st.title("🍽️ Recruit Restaurant Visitor Forecasting")

# ── KagglePro: About Expander

with st.expander("ℹ️ About this Competition"):

    st.markdown(

        """

        **Competition:** [Recruit Restaurant Visitor Forecasting](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting)  \n

        **Type:** Time Series Regression &nbsp;|&nbsp; **Metric:** RMSLE  \n


        Rezervasyon ve ziyaret verilerini kullanarak restoran ziyaretçi sayısını tahmin ediyoruz.


        > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*

        """

    )

st.markdown("Predict future visitor numbers for restaurants.")

if model is None or encoder is None:
    st.error("Model or Encoder not found! Please run notebook.ipynb first.")
else:
    tab1, tab2 = st.tabs(["🎯 Single Prediction", "📂 Batch Prediction"])
    
    # --- Single ---
    with tab1:
        st.header("Single Data Entry")
        
        col1, col2 = st.columns(2)
        with col1:
            # Dropdown for Store ID (using classes from encoder)
            store_ids = encoder.classes_
            selected_store = st.selectbox("Select Store ID", store_ids)
            input_date = st.date_input("Visit Date", datetime(2017, 4, 23))
            
        with col2:
            is_holiday = st.checkbox("Is Holiday?", value=False)
            
        if st.button("Predict Visitor Count"):
            store_encoded = encoder.transform([selected_store])[0]
            feature_cols = ['air_store_id_encoded', 'year', 'month', 'day', 'day_of_week_num', 'holiday_flg']
            features = pd.DataFrame(
                [[store_encoded, input_date.year, input_date.month, input_date.day,
                  input_date.weekday(), 1 if is_holiday else 0]],
                columns=feature_cols
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                pred_log = model.predict(features)
            pred = max(0, int(np.expm1(pred_log)[0]))
            
            st.success(f"Predicted Visitors: **{pred}**")
            st.metric("Visitors", pred)

    # --- Batch ---
    with tab2:
        st.header("Batch Prediction")
        st.write("Upload CSV with 'id' column (format: air_store_id_YYYY-MM-DD)")
        
        uploaded = st.file_uploader("Upload CSV", type=['csv'])
        
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                if 'id' in df.columns:
                    # Parse ID
                    df['air_store_id'] = df['id'].apply(lambda x: '_'.join(x.split('_')[:2]))
                    df['visit_date'] = df['id'].apply(lambda x: x.split('_')[-1])
                    df['visit_date'] = pd.to_datetime(df['visit_date'])
                    
                    # Date Features
                    df['year'] = df['visit_date'].dt.year
                    df['month'] = df['visit_date'].dt.month
                    df['day'] = df['visit_date'].dt.day
                    df['day_of_week_num'] = df['visit_date'].dt.dayofweek
                    
                    # Holiday
                    df['holiday_flg'] = df['day_of_week_num'].apply(lambda x: 1 if x >= 5 else 0)
                    
                    # Encode
                    valid_stores = set(encoder.classes_)
                    df = df[df['air_store_id'].isin(valid_stores)].copy()
                    df['air_store_id_encoded'] = encoder.transform(df['air_store_id'])
                    
                    X_batch = df[['air_store_id_encoded', 'year', 'month', 'day', 'day_of_week_num', 'holiday_flg']]
                    
                    preds = np.expm1(model.predict(X_batch))
                    df['visitors'] = np.maximum(preds, 0).astype(int)
                    
                    st.subheader("Prediction Results")
                    st.dataframe(df[['id', 'visitors']].head(10))
                    
                    # Download
                    csv = df[['id', 'visitors']].to_csv(index=False).encode('utf-8')
                    st.download_button("Download Predictions", csv, "submission.csv", "text/csv")
                    
                else:
                    st.error("CSV must have 'id' column.")
            except Exception as e:
                st.error(f"Error: {e}")

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>12_RecruitRestaurant_TS</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: RMSLE"
    "</div>",
    unsafe_allow_html=True,
)
