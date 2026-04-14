import streamlit as st
from src.interface import predict
from src.risk_analysis import risk_level

st.set_page_config(page_title="Mental Health AI", layout="centered")

st.title("🧠 Mental Health AI Assistant")

if "chat" not in st.session_state:
    st.session_state.chat = []

user_input = st.chat_input("How are you feeling?")

if user_input:
    label, confidence = predict(user_input)
    risk = risk_level(label)

    st.session_state.chat.append(("You", user_input))
    st.session_state.chat.append(("AI", f"{label} ({confidence:.2f}) - {risk}"))

for sender, msg in st.session_state.chat:
    st.write(f"**{sender}:** {msg}")

if "HIGH RISK" in str(st.session_state.chat):
    st.error("⚠️ Please consider seeking professional help.")