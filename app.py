import streamlit as st
import sqlite3
import json
import numpy as np
import pandas as pd
import cv2
import os
from PIL import Image
import google.generativeai as genai
import plotly.express as px
from pdf2image import convert_from_bytes

# CONFIG
DB_NAME = "receipts.db"

st.set_page_config(
    page_title="Receipt Intelligence Vault",
    layout="wide",
    page_icon="🧾"
)

def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
local_css("style.css")



# DATABASE
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS receipts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            merchant TEXT,
            date TEXT,
            total REAL,
            currency TEXT,
            items TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_to_db(data):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        INSERT INTO receipts (merchant, date, total, currency, items)
        VALUES (?, ?, ?, ?, ?)
    """, (
        data.get("merchant"),
        data.get("date"),
        data.get("total"),
        data.get("currency"),
        json.dumps(data.get("items", []))
    ))
    conn.commit()
    conn.close()

init_db()

# IMAGE PREPROCESS
def preprocess_image(image: Image.Image):
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur

def preprocess_and_binarize(image: Image.Image):
    # Convert PIL → NumPy
    img = np.array(image)

    # RGB → Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Noise removal
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive Threshold (best for receipts)
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    return binary


# GEMINI ANALYSIS
def analyze_receipt(image):
    prompt = """
Extract receipt data strictly in JSON:

{
  "merchant": "string",
  "date": "string",
  "total": number,
  "currency": "string",
  "tax": number,
  "card": "present/absent",
  "items": [
    {"name": "string", "qty": number, "price": number}
  ]
}

Return ONLY valid JSON.
"""
    response = model.generate_content([prompt, image])
    clean = response.text.replace("```json", "").replace("```", "").strip()
    return json.loads(clean)

# SIDEBAR
with st.sidebar:
    st.header("🔐 API Configuration")
    api_key = st.text_input("Gemini API Key", type="password")

    if st.button("Clear Database"):
        if os.path.exists(DB_NAME):
            os.remove(DB_NAME)
        init_db()
        st.success("Database Reset")
        st.rerun()

if api_key:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")

# MAIN UI
# st.title("📇 Receipt and Invoice Digitizer")
st.image(r"D:\projects\python\infosys\assets\syn1.PNG")
tab1, tab2 = st.tabs(["📩 Upload & Vault", "📊 Analytical Dashboard"])

# 
with tab1:
    # col1, col2 = st.columns([1.5, 1])

    # with col1:
    file = st.file_uploader("Upload Receipt (Image or PDF)", type=["jpg","jpeg","png","pdf"])

    if file:
        if file.type == "application/pdf":
            images = convert_from_bytes(file.read())
        else:
            images = [Image.open(file).convert("RGB")]

        for img in images:
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**Original Image**")
                st.image(img, caption="Original image", use_container_width=True)
                

                if st.button("Process & Save"):
                    if not api_key:
                        st.error("API Key Required")
                    else:
                        with st.spinner("Analyzing receipt..."):
                            # processed = preprocess_image(img)
                            result = analyze_receipt(img)
                            save_to_db(result)
                            st.success("Receipt stored successfully")
                            st.json(result)
                            st.rerun()

            with c2:
                show_preprocess = st.checkbox("**Show Preprocessed Image**", value=True)
                # st.markdown("**Show Preprocessed Image**")
                if show_preprocess:
                    bin_img = preprocess_and_binarize(img)
                    st.image(bin_img, caption="Binarized & Preprocessed", use_container_width=True)
            
            with c3:
                st.markdown("**JSON Raw Output**")
                result = analyze_receipt(img)        
                st.json(result)

    # with col2:
    st.subheader("Stored Receipts")
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql("SELECT merchant, date, total, currency, timestamp FROM receipts", conn)
    conn.close()
    st.dataframe(df, use_container_width=True)

# TAB 2 
with tab2:
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql("SELECT * FROM receipts", conn)
    conn.close()

    if not df.empty:
        df["total"] = pd.to_numeric(df["total"], errors="coerce")

        c1, c2 = st.columns(2)

        with c1:
            fig1 = px.pie(
                df.groupby("merchant")["total"].sum().reset_index(),
                values="total",
                names="merchant",
                hole=0.4,
                title="Spending by Merchant (pie chart)",
                template="plotly_white"
            )
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            fig2 = px.bar(
                df.groupby("merchant")["total"].sum().reset_index(),
                x="merchant",
                y="total",
                title="Total Expenses per Merchant (bar)",
                template="plotly_white"
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No data available yet.")
