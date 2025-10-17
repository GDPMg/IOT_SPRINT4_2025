# dash.py
import streamlit as st
import pandas as pd
import requests
from datetime import datetime, timedelta

API = "http://localhost:8000"

st.set_page_config(page_title="Face Login – Eventos", layout="wide")
st.title("📸 Face Login – Tentativas, Sucesso e Falhas")

with st.sidebar:
    st.markdown("### Filtros")
    limit = st.slider("Eventos a exibir", 50, 2000, 400, 50)
    alvo  = st.text_input("Conta alvo (target_user)", "")
    janela = st.selectbox("Janela", ["Tudo", "Últ. 1h", "Últ. 6h", "Hoje"])

try:
    data = requests.get(f"{API}/events/recent", params={"limit": limit}, timeout=4).json()
    items = data.get("items", [])
except Exception as e:
    st.error(f"Falha ao consultar API: {e}")
    items = []

df = pd.DataFrame(items)
if df.empty:
    st.info("Sem eventos por enquanto. Rode o reconhecedor.")
    st.stop()

df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert(None)
df = df.sort_values("ts", ascending=False)

if alvo:
    df = df[df["target_user"].fillna("") == alvo]

now = datetime.now()
if janela == "Últ. 1h":
    df = df[df["ts"] >= now - timedelta(hours=1)]
elif janela == "Últ. 6h":
    df = df[df["ts"] >= now - timedelta(hours=6)]
elif janela == "Hoje":
    df = df[df["ts"].dt.date == now.date()]

total = len(df)
succ = (df["outcome"] == "success").sum() if "outcome" in df else 0
fail_ko = (df["outcome"] == "fail_known_other").sum() if "outcome" in df else 0
fail_unk = (df["outcome"] == "fail_unknown").sum() if "outcome" in df else 0
rate = (succ / total * 100) if total else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Tentativas", total)
k2.metric("Sucessos", succ)
k3.metric("Falhas (other / unknown)", f"{fail_ko} / {fail_unk}")
k4.metric("Taxa de sucesso", f"{rate:.1f}%")

st.subheader("📊 Sucesso por conta alvo (target_user)")
if "target_user" in df.columns and "outcome" in df.columns:
    grp = df.groupby("target_user")["outcome"].value_counts().unstack(fill_value=0)
    grp["taxa_sucesso_%"] = (grp.get("success", 0) / grp.sum(axis=1) * 100).round(1)
    st.dataframe(grp.sort_values("taxa_sucesso_%", ascending=False),
                 use_container_width=True)

st.subheader("📝 Últimos eventos")
cols_show = ["ts","target_user","user_name","outcome","confidence","decision",
             "device_id","source","frame","notes"]
cols_show = [c for c in cols_show if c in df.columns]
st.dataframe(df[cols_show].head(limit), use_container_width=True, height=460)

st.caption("Legenda: "
           "`success` = reconheceu o dono da conta • "
           "`fail_known_other` = reconheceu outra pessoa • "
           "`fail_unknown` = ninguém reconhecido.")
