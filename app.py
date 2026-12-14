"""FruitShop AI (QR version) - a tiny beginner-friendly app for fruit & vegetable sellers.

1) Every fruit/vegetable has a QR code. Scan it -> see description + nutrition -> add to stock.
2) Ask "Can I eat this with <medical condition>?" -> an open-source LLM answers.
3) A tab makes printable QR codes for your items.

Uses ONE free API (Groq) that hosts an open-source model (Qwen 3.8 27B).
Set your key first:  GROQ_API_KEY=gsk_...   (see README)
"""
import io
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import qrcode
import streamlit as st
from groq import Groq

# If Groq ever retires this model, copy a new id from console.groq.com/docs/models
MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
STOCK_FILE = Path("stock.json")
INFO_FILE = Path("info_cache.json")   # remembers fruit info so we don't ask the AI twice
QR_PREFIX = "fruitshop:"              # QR text looks like  fruitshop:apple


# ---------- tiny "database": JSON files ----------
def load_stock() -> pd.DataFrame:
    if STOCK_FILE.exists():
        return pd.DataFrame(json.loads(STOCK_FILE.read_text()))
    return pd.DataFrame({"item": pd.Series(dtype="str"), "quantity": pd.Series(dtype="int")})


def save_stock(df: pd.DataFrame) -> None:
    df = df.dropna(subset=["item"])
    df["item"] = df["item"].str.strip().str.lower()
    df = df[df["item"] != ""].groupby("item", as_index=False)["quantity"].sum()
    STOCK_FILE.write_text(json.dumps(df.to_dict("records"), indent=2))


def add_to_stock(item: str, qty: int) -> None:
    save_stock(pd.concat([load_stock(), pd.DataFrame([{"item": item, "quantity": qty}])],
                         ignore_index=True))


# ---------- QR helpers ----------
def make_qr(item: str) -> bytes:
    """Return a PNG image (bytes) of the QR code for an item."""
    img = qrcode.make(QR_PREFIX + item.strip().lower())
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def read_qr(image_bytes: bytes) -> str | None:
    """Return the item name found in a QR photo, or None."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    detector = cv2.QRCodeDetector()
    text, _, _ = detector.detectAndDecode(img)
    if not text:  # second try: bigger picture helps with small QR codes
        text, _, _ = detector.detectAndDecode(cv2.resize(img, None, fx=2, fy=2))
    if not text:
        return None
    text = text.strip().lower()
    return text[len(QR_PREFIX):] if text.startswith(QR_PREFIX) else text


# ---------- AI helpers ----------
def clean(text: str) -> str:
    """Remove the model's hidden 'thinking' part, if it prints one."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def client() -> Groq:
    key = os.getenv("GROQ_API_KEY") or st.session_state.get("key", "")
    if not key:
        raise RuntimeError("Please paste your free Groq API key in the sidebar.")
    return Groq(api_key=key)


def get_info(item: str) -> dict:
    """Description + nutrition for a fruit/vegetable (cached after the first time)."""
    cache = json.loads(INFO_FILE.read_text()) if INFO_FILE.exists() else {}
    if item in cache:
        return cache[item]
    prompt = (
        f"Give facts about the fruit or vegetable: {item}. Reply ONLY with JSON like: "
        '{"description": "2 simple sentences", "calories": 52, "carbs_g": 14, "sugar_g": 10, '
        '"fibre_g": 2.4, "protein_g": 0.3, "fat_g": 0.2, "key_vitamins": "Vitamin C, Potassium", '
        '"benefits": "one short sentence"}. '
        "All numbers are per 100 grams. If this is not a fruit or vegetable, use "
        '{"error": "not a fruit or vegetable"}.'
    )
    reply = client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_completion_tokens=2048,
    ).choices[0].message.content
    reply = clean(reply)
    try:
        info = json.loads(reply)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", reply, re.S)
        info = json.loads(match.group()) if match else {"error": "could not read AI answer"}
    if "error" not in info:  # only remember good answers
        cache[item] = info
        INFO_FILE.write_text(json.dumps(cache, indent=2))
    return info


def health_advice(food: str, condition: str) -> str:
    prompt = (
        f"I have {condition}. Can I eat {food}? In simple words, answer: "
        "1) Yes / Limit / Avoid, 2) why (sugar, potassium, fibre, etc.), "
        "3) a safe portion size, 4) one tip. Keep it under 120 words."
    )
    reply = client().chat.completions.create(
        model=MODEL,
        max_completion_tokens=2048,
        messages=[
            {"role": "system", "content": "You are a friendly nutrition helper. "
             "You are not a doctor; remind the user to confirm with their doctor."},
            {"role": "user", "content": prompt},
        ],
    ).choices[0].message.content
    return clean(reply)


def show_info(item: str, info: dict) -> None:
    st.subheader(item.title())
    st.write(info.get("description", ""))
    cols = st.columns(5)
    for col, (label, key, unit) in zip(cols, [
        ("Calories", "calories", ""), ("Carbs", "carbs_g", " g"), ("Sugar", "sugar_g", " g"),
        ("Fibre", "fibre_g", " g"), ("Protein", "protein_g", " g")]):
        col.metric(label, f"{info.get(key, '?')}{unit}")
    st.write(f"**Vitamins/minerals:** {info.get('key_vitamins', '?')}")
    st.write(f"**Benefits:** {info.get('benefits', '?')}")
    st.caption("Values are per 100 g and come from AI, so treat them as approximate.")


# ---------- UI ----------
st.set_page_config(page_title="FruitShop AI", page_icon="🍎")
st.title("🍎 FruitShop AI")
if not os.getenv("GROQ_API_KEY"):
    st.sidebar.text_input("Groq API key (free)", type="password", key="key",
                          help="Get one at console.groq.com/keys")
tab_scan, tab_stock, tab_health, tab_qr = st.tabs(
    ["📷 Scan QR", "📦 Stock", "🩺 Can I eat this?", "🖨️ Make QR codes"])

with tab_scan:
    st.write("Point the camera at a fruit/vegetable QR code (or upload a photo of it).")
    photo = st.camera_input("Scan") or st.file_uploader("...or upload", type=["jpg", "jpeg", "png"])
    typed = st.text_input("QR not working? Type the name instead", placeholder="e.g. apple")

    if photo and st.button("Read QR"):
        name = read_qr(photo.getvalue())
        if name:
            st.session_state["current"] = name
        else:
            st.error("No QR code found. Move closer, keep it flat and well lit, then try again.")
    if typed and st.button("Look up name"):
        st.session_state["current"] = typed.strip().lower()

    current = st.session_state.get("current")
    if current:
        try:
            with st.spinner("Getting information..."):
                info = get_info(current)
            if "error" in info:
                st.warning(f"'{current}' doesn't look like a fruit or vegetable ({info['error']}).")
            else:
                show_info(current, info)
                qty = st.number_input("How many to add to stock?", min_value=1, value=1, step=1)
                if st.button("➕ Add to stock"):
                    add_to_stock(current, int(qty))
                    st.success(f"Added {int(qty)} x {current} to stock.")
        except Exception as e:
            st.error(f"AI request failed: {e}")

with tab_stock:
    st.caption("Edit numbers directly, or delete rows, then press Save.")
    stock = st.data_editor(load_stock(), num_rows="dynamic", key="stock")
    if st.button("💾 Save stock"):
        save_stock(stock)
        st.success("Saved!")

with tab_health:
    stock_items = load_stock()["item"].tolist()
    food = st.selectbox("Fruit / vegetable from your stock", stock_items) if stock_items else None
    food = st.text_input("Or type any fruit/vegetable",
                         value=st.session_state.get("current") or food or "")
    condition = st.text_input("Medical condition", placeholder="e.g. diabetes, high blood pressure")
    if st.button("Ask AI") and food and condition:
        with st.spinner("Thinking..."):
            try:
                st.markdown(health_advice(food, condition))
            except Exception as e:
                st.error(f"AI request failed: {e}")
    st.caption("⚠️ General information only, not medical advice.")

with tab_qr:
    st.write("Type your fruits/vegetables (comma separated). Print the QR codes and stick one "
             "on each crate or price tag.")
    names = st.text_input("Items", value="apple, banana, tomato")
    for n in [x.strip().lower() for x in names.split(",") if x.strip()][:30]:
        png = make_qr(n)
        c1, c2 = st.columns([1, 2])
        c1.image(png, width=140)
        c2.write(f"**{n.title()}**")
        c2.download_button("Download PNG", png, file_name=f"qr_{n}.png", mime="image/png",
                           key=f"dl_{n}")