from unittest import result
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
import hashlib
from pdf2image import convert_from_bytes
import re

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
    
    # Existing Table: Receipts (keeping as is)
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

    # Table: Users
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name VARCHAR(100),
            email VARCHAR(100) UNIQUE,
            password_hash VARCHAR(255)
        )
    """)

    # Table: Invoices
    c.execute("""
    CREATE TABLE IF NOT EXISTS invoices (
        invoice_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        vendor_name VARCHAR(100),
        invoice_number VARCHAR(100),
        invoice_date DATE,
        total_amount DECIMAL(10,2),
        tax_amount DECIMAL(10,2),
        currency VARCHAR(10),
        file_path VARCHAR(255),
        FOREIGN KEY (user_id) REFERENCES users(user_id),
        UNIQUE (vendor_name, invoice_number)
    )
""")

    # Table: LineItems
    c.execute("""
        CREATE TABLE IF NOT EXISTS lineitems (
            item_id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_id INTEGER,
            description VARCHAR(255) NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price DECIMAL(10,2) NOT NULL,
            total_price DECIMAL(10,2) NOT NULL,
            FOREIGN KEY (invoice_id) REFERENCES invoices(invoice_id)
        )
    """)

    # Categories table (keeping as is)
    c.execute("""
        CREATE TABLE IF NOT EXISTS categories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def register_user(name, email, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)", 
                  (name, email, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def login_user(email, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE email = ? AND password_hash = ?", 
              (email, hash_password(password)))
    user = c.fetchone()
    conn.close()
    return user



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

def save_invoice_and_items(user_id, data, file_path=None):
    """
    Saves invoice into invoices table and items into lineitems table.
    Returns invoice_id.
    """
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    try:
        # 1) Insert into invoices
        c.execute("""
            INSERT INTO invoices (
                user_id,
                vendor_name,
                invoice_number,
                invoice_date,
                total_amount,
                tax_amount,
                currency,
                file_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            data.get("merchant"),
            data.get("invoice_number"),
            data.get("date"),
            float(data.get("total") or 0),
            float(data.get("tax") or 0),
            data.get("currency"),
            file_path
        ))

        invoice_id = c.lastrowid  # 🔥 very important

        # 2) Insert items into lineitems
        items = data.get("items", [])

        for item in items:
            description = item.get("name", "Unknown Item")
            quantity = int(item.get("qty") or 1)
            unit_price = float(item.get("price") or 0)
            total_price = float(item.get("itemtotal") or (quantity * unit_price))

            c.execute("""
                INSERT INTO lineitems (
                    invoice_id,
                    description,
                    quantity,
                    unit_price,
                    total_price
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                invoice_id,
                description,
                quantity,
                unit_price,
                total_price
            ))

        conn.commit()
        return invoice_id

    except Exception as e:
        conn.rollback()
        raise e

    finally:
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

def analyze_receipt(model, image):
    prompt = """
You are a financial document analysis engine.

Analyze the receipt image carefully and extract structured data with 
high numerical accuracy and internal consistency.

IMPORTANT RULES:
- Perform arithmetic validation before responding.
- Ensure item totals, subtotal, tax, and total are mathematically consistent.
- If printed values conflict, prefer line-item math over printed subtotal.
- Normalize all numbers to decimals (no symbols).
- Do NOT hallucinate missing values; return null if unavailable.
- Date must be normalized to MM/DD/YYYY if possible.
- Currency must be a valid ISO or symbol (USD, $, INR, etc).
- Item totals must equal qty × price (recalculate if incorrect).
- Subtotal must equal sum of item totals (recalculate if incorrect).
- Total must equal subtotal + tax (recalculate if incorrect).

EXTRACT STRICTLY IN THIS JSON FORMAT ONLY:

{
  "merchant": "string | null",
  "invoice_number": "string | null",
  "telephone": "string | null",
  "date": "MM/DD/YYYY | null",
  "time": "HH:MM | null",
  "currency": "string | null",
  "items": [
    {
      "name": "string",
      "qty": number,
      "price": number,
      "itemtotal": number
    }
  ],
  "subtotal": number,
  "tax": number,
  "total": number,
  "payment_method": "card | cash | unknown"
}

OUTPUT REQUIREMENTS:
- Return ONLY valid JSON
- No explanations
- No markdown
- No comments
"""
    response = model.generate_content([prompt, image])
    clean = response.text.replace("```json", "").replace("```", "").strip()
    return json.loads(clean)

def login_page():
    st.image(r"D:\projects\python\infosys\assets\syn1.PNG", width=200)
    st.title("Welcome to Receipt Vault")
    
    choice = st.radio("Login or Register", ["Login", "Register"], horizontal=True)
    
    if choice == "Login":
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            user = login_user(email, password)
            if user:
                st.session_state["logged_in"] = True
                st.session_state["user_info"] = user
                st.success(f"Welcome back, {user[1]}!")
                st.rerun()
            else:
                st.error("Invalid Email/Password")
                
    else:
        new_name = st.text_input("Full Name")
        new_email = st.text_input("Email")
        new_password = st.text_input("Password", type="password")
        if st.button("Sign Up"):
            if register_user(new_name, new_email, new_password):
                st.success("Account created! Please switch to Login.")
            else:
                st.error("Email already exists.")
                
                
def format_invoice_text(data):
    date = data.get("date", "N/A")
    vendor = data.get("merchant", "N/A")
    invoice_number = data.get("invoice_number", "N/A")
    currency = data.get("currency", "$")  # fallback
    
    subtotal = data.get("subtotal", 0)
    tax = data.get("tax", 0)
    total = data.get("total", 0)

    lines = []
    lines.append(f"DATE - {date}")
    lines.append(f"Vendor Name - {vendor}")
    lines.append(f"Invoice Number - {invoice_number}")
    lines.append(f"Subtotal: {currency}{subtotal}")
    lines.append(f"Tax: {currency}{tax}")
    lines.append(f"Total: {currency}{total}")
    lines.append("")  # blank line
    lines.append("List item")
    

    items = data.get("items", [])

    for i, item in enumerate(items, start=1):
        name = item.get("name", "Unknown")
        qty = item.get("qty", 1)
        price = item.get("price", 0)
        itemtotal = item.get("itemtotal", qty * price)

        lines.append(
            f"item{i}  {name} * {qty} @ {currency}{price} = {currency}{itemtotal}"
        )

    return "\n".join(lines)

def is_duplicate_invoice(vendor_name, invoice_number, user_id, db_path=DB_NAME):
    if not vendor_name or not invoice_number:
        return False
        
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    # Using COUNT(*) to see how many times this specific pair exists for this user
    c.execute("""
        SELECT COUNT(*) 
        FROM invoices 
        WHERE LOWER(TRIM(vendor_name)) = LOWER(TRIM(?)) 
          AND TRIM(invoice_number) = TRIM(?)
          AND user_id = ?
    """, (vendor_name, invoice_number, user_id))

    row_count = c.fetchone()[0]
    conn.close()

    # Logic: If it exists at least once, it's a duplicate
    return row_count > 0

# def format_validation(data, db_path="receipts.db"):
#     lines = []

#     subtotal = float(data.get("subtotal", 0))
#     tax = float(data.get("tax", 0))
#     total = float(data.get("total", 0))
#     invoice_number = data.get("invoice_number")
#     date = data.get("date", "N/A")
#     vendor = data.get("merchant", "N/A")

#     # ✅ Total validation
#     if round(subtotal + tax, 2) == round(total, 2):
#         lines.append("✅ Total Validation")
#         lines.append(f"Subtotal ({subtotal}) + Tax ({tax}) = Total ({total})")
#     else:
#         lines.append("❌ Total Validation")
#         lines.append(f"Subtotal + Tax ≠ Total")

#     # ✅ Duplicate invoice check
#     if is_duplicate_invoice(vendor, invoice_number):
#         lines.append("❌ Duplicate Detection")
#         lines.append(f"Invoice '{invoice_number}' already exists for {vendor}")
#     else:
#         lines.append("✅ Duplicate Detection")
#         lines.append("No duplicate found")

#     # # ✅ Tax rate validation
#     # actual_tax_rate = (tax / subtotal * 100) if subtotal else 0
#     # if abs(actual_tax_rate - EXPECTED_TAX_RATE) <= 0.5:
#     #     lines.append("✅ Tax Rate Validation")
#     #     lines.append(f"Expected: {EXPECTED_TAX_RATE}%, Actual: {actual_tax_rate:.2f}%")
#     # else:
#     #     lines.append("❌ Tax Rate Validation")
#     #     lines.append(f"Expected: {EXPECTED_TAX_RATE}%, Actual: {actual_tax_rate:.2f}%")

#     # ✅ Date format validation (MM/DD/YYYY)
#     if re.match(r"\d{2}/\d{2}/\d{4}", date):
#         lines.append("✅ Date Format")
#         lines.append("Valid date format: MM/DD/YYYY")
#     else:
#         lines.append("❌ Date Format")
#         lines.append("Invalid date format")

#     # ✅ Required fields check
#     required_fields = ["date", "merchant", "invoice_number", "subtotal", "tax", "total", "items"]
#     missing = [f for f in required_fields if not data.get(f)]

#     if not missing:
#         lines.append("✅ Required Fields")
#         lines.append("All required fields present")
#     else:
#         lines.append("❌ Required Fields")
#         lines.append(f"Missing fields: {', '.join(missing)}")

#     return "\n".join(lines)
def format_validation(data, user_id, db_path="receipts.db", just_saved_invoice=None):
    """
    Validates invoice data including duplicate checks for specific user.
    just_saved_invoice: invoice_number that was just saved in this session (to avoid self-flagging as duplicate)
    """
    lines = []

    subtotal = float(data.get("subtotal", 0))
    tax = float(data.get("tax", 0))
    total = float(data.get("total", 0))
    invoice_number = data.get("invoice_number")
    date = data.get("date", "N/A")
    vendor = data.get("merchant", "N/A")

    # ✅ Total validation
    if round(subtotal + tax, 2) == round(total, 2):
        lines.append("✅ Total Validation")
        lines.append(f"Subtotal ({subtotal}) + Tax ({tax}) = Total ({total})")
    else:
        lines.append("❌ Total Validation")
        lines.append(f"Subtotal + Tax ≠ Total")

    # ✅ Duplicate invoice check (FIXED: excludes the invoice just saved)
    if not invoice_number:
        lines.append("⚠️ Duplicate Detection")
        lines.append("Invoice number missing - cannot check duplicates")
    elif just_saved_invoice and invoice_number == just_saved_invoice:
        lines.append("✅ Duplicate Detection")
        lines.append("New invoice (successfully saved)")
    elif is_duplicate_invoice(vendor, invoice_number, user_id, db_path):
        lines.append("❌ Duplicate Detection")
        lines.append(f"Invoice '{invoice_number}' already exists for {vendor}")
    else:
        lines.append("✅ Duplicate Detection")
        lines.append("No duplicate found")

    # ✅ Date format validation (MM/DD/YYYY)
    if date and re.match(r"\d{2}/\d{2}/\d{4}", date):
        lines.append("✅ Date Format")
        lines.append("Valid date format: MM/DD/YYYY")
    else:
        lines.append("❌ Date Format")
        lines.append("Invalid date format")

    # ✅ Required fields check
    required_fields = ["date", "merchant", "invoice_number", "subtotal", "tax", "total", "items"]
    missing = [f for f in required_fields if not data.get(f)]

    if not missing:
        lines.append("✅ Required Fields")
        lines.append("All required fields present")
    else:
        lines.append("❌ Required Fields")
        lines.append(f"Missing fields: {', '.join(missing)}")

    return "\n".join(lines)


def main_app():
    # FIXED: Get user_id at the start so it's available everywhere in main_app
    current_user_id = st.session_state["user_info"][0]
    
    # SIDEBAR
    with st.sidebar:
        st.header("🔐 API Configuration")
        api_key = st.text_input("Gemini API Key", type="password")
        if st.sidebar.button("Logout"):
            st.session_state["logged_in"] = False
            st.rerun()
        if st.button("Clear Database"):
            if os.path.exists(DB_NAME):
                os.remove(DB_NAME)
                st.session_state["logged_in"] = False
                st.rerun()
            init_db()
            # Clear session state related to uploads
            for key in ["last_result", "just_saved_invoice", "current_file"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("Database Reset")
            st.rerun()

    if not api_key:
        st.warning("Please enter your Gemini API Key in the sidebar to begin.")
        st.stop()
    
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")
    
    st.image(r"D:\projects\python\infosys\assets\syn1.PNG")
    tab1, tab2 = st.tabs(["📩 Upload & Vault", "📊 Analytical Dashboard"])

    with tab1:
        file = st.file_uploader("Upload Receipt (Image or PDF)", type=["jpg","jpeg","png","pdf"])

        # FIXED: Reset state when new file uploaded to avoid stale validation
        if file:
            current_file_name = file.name
            if st.session_state.get("current_file") != current_file_name:
                # New file uploaded, clear previous results
                st.session_state["current_file"] = current_file_name
                if "last_result" in st.session_state:
                    del st.session_state["last_result"]
                if "just_saved_invoice" in st.session_state:
                    del st.session_state["just_saved_invoice"]
        else:
            # No file uploaded, ensure no stale results shown
            if "last_result" in st.session_state:
                del st.session_state["last_result"]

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
                    
                    if st.button("Process & Save", key="process_btn"):
                        if not api_key:
                            st.error("API Key Required")
                        else:
                            with st.spinner("Analyzing receipt..."):
                                result = analyze_receipt(model, img)
                                st.session_state["last_result"] = result  

                                vendor = result.get("merchant")
                                invoice_number = result.get("invoice_number")

                                # Check for duplicates before saving
                                if is_duplicate_invoice(vendor, invoice_number, current_user_id):
                                    st.error(f"❌ Duplicate Found: Invoice {invoice_number} is already in your vault.")
                                    # Don't clear last_result so user can see what was extracted
                                else:
                                    invoice_id = save_invoice_and_items(current_user_id, result)
                                    st.session_state["just_saved_invoice"] = invoice_number  # Track what we just saved
                                    st.success(f"✅ Success! Invoice ID: {invoice_id}")
                                    st.rerun()

                with c2:
                    show_preprocess = st.checkbox("**Show Preprocessed Image**", value=True, key="preprocess_check")
                    if show_preprocess:
                        bin_img = preprocess_and_binarize(img)
                        st.image(bin_img, caption="Binarized & Preprocessed", use_container_width=True)
                
                with c3:
                    st.markdown("**OCR Raw Output**")
                    conn = sqlite3.connect(DB_NAME)
                    df_invoices = pd.read_sql("SELECT * FROM invoices ORDER BY invoice_id DESC LIMIT 5", conn)
                    df_items = pd.read_sql("SELECT * FROM lineitems ORDER BY item_id DESC LIMIT 10", conn)
                    conn.close()
                    
                    st.markdown("*Recent Invoices:*")
                    st.dataframe(df_invoices, use_container_width=True, hide_index=True)
                    st.markdown("*Recent Line Items:*")
                    st.dataframe(df_items, use_container_width=True, hide_index=True)

            # Show extraction and validation details only if we have results
            if "last_result" in st.session_state:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Field Extraction**")
                    st.code(format_invoice_text(st.session_state["last_result"]))
                    
                with c2:
                    st.markdown("**Validation**")
                    # FIXED: Pass the just_saved_invoice to avoid flagging as duplicate of itself
                    st.code(format_validation(
                        st.session_state["last_result"], 
                        current_user_id,
                        just_saved_invoice=st.session_state.get("just_saved_invoice")
                    ))
                    
                with c3:
                    st.markdown("**Database Storage**")
                    conn = sqlite3.connect(DB_NAME)
                    df_invoices = pd.read_sql(
                        "SELECT invoice_id, invoice_date, vendor_name, total_amount FROM invoices WHERE user_id = ?", 
                        conn, 
                        params=(current_user_id,)
                    )
                    conn.close()
                    st.dataframe(df_invoices, use_container_width=True, hide_index=True)

    # TAB 2 
    with tab2:
        conn = sqlite3.connect(DB_NAME)
        # Only show current user's data
        df = pd.read_sql("SELECT * FROM invoices WHERE user_id = ?", conn, params=(current_user_id,))
        conn.close()

        if not df.empty:
            df["total_amount"] = pd.to_numeric(df["total_amount"], errors="coerce")

            c1, c2 = st.columns(2)

            with c1:
                fig1 = px.pie(
                    df.groupby("vendor_name")["total_amount"].sum().reset_index(),
                    values="total_amount",
                    names="vendor_name",
                    hole=0.4,
                    title="Spending by Vendor",
                    template="plotly_white"
                )
                st.plotly_chart(fig1, use_container_width=True)

            with c2:
                fig2 = px.bar(
                    df.groupby("vendor_name")["total_amount"].sum().reset_index(),
                    x="vendor_name",
                    y="total_amount",
                    title="Total Expenses per Vendor",
                    template="plotly_white"
                )
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No data available yet.")


# Initialize session state
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

# Screen Routing
if not st.session_state["logged_in"]:
    login_page()
else:
    main_app()
    # API KEY
    # AIzaSyDDu_qUUs1RwbXtgCW_y15RZaDJRfswWL4
    
    # Rest of your code: st.title, tab1, tab2 etc.

