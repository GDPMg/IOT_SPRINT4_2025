import streamlit as st
import pandas as pd
import requests, time
from datetime import datetime, timedelta
from pathlib import Path

API = "http://localhost:8000"      
DATA_DIR = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title="Face Login Gate", layout="centered")
st.title("🔐 Face Login Gate")

candidatos = [p.name for p in DATA_DIR.iterdir() if p.is_dir()] if DATA_DIR.exists() else []
alvo = st.selectbox("Conta alvo (target_user)", options=candidatos or ["guilherme"])
timeout = st.slider("Janela de validação (segundos)", 5, 30, 12)
poll = 0.5 

colA, colB = st.columns(2)
with colA:
    run = st.button("✅ Validar por Face")
with colB:
    st.caption("Abra/rode o reconhecedor ao mesmo tempo.")

st.divider()

def fetch_recent(limit=400):
    try:
        r = requests.get(f"{API}/events/recent", params={"limit": limit}, timeout=3)
        r.raise_for_status()
        items = r.json().get("items", [])
        df = pd.DataFrame(items)
        if not df.empty:
            df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert(None)
            df = df.sort_values("ts", ascending=False)
        return df
    except Exception as e:
        st.error(f"Falha ao consultar API: {e}")
        return pd.DataFrame()

if run:
    t0 = datetime.now()
    deadline = t0 + timedelta(seconds=timeout)

    status = st.empty()
    history_ph = st.empty()

    aprovado = False
    motivo = "timeout"

    with st.status("Aguardando reconhecimento… Olhe para a câmera / deixe o vídeo rodar.", state="running") as s:
        while datetime.now() < deadline and not aprovado:
            df = fetch_recent(limit=600)
            if not df.empty:
                janela_df = df[df["ts"] >= (t0 - timedelta(seconds=2))]

                ok = janela_df[
                    (janela_df["target_user"] == alvo) &
                    (janela_df["outcome"] == "success")
                ]
                if not ok.empty:
                    aprovado = True
                    motivo = "success"
                    break

                ultimo = janela_df[janela_df["target_user"] == alvo].head(10)
                if not ultimo.empty:
                    last = ultimo.iloc[0]
                    s.update(label=f"Último: {last['user_name']} → {last['outcome']}  (conf={last.get('confidence', 0):.0f})")

                history_ph.dataframe(
                    janela_df[["ts","target_user","user_name","outcome","confidence","decision","device_id"]].head(20),
                    use_container_width=True, height=300
                )

            time.sleep(poll)

        if aprovado:
            s.update(label="✅ Acesso concedido", state="complete")
        else:
            s.update(label="⛔ Acesso negado (tempo esgotado)", state="error")

    if aprovado:
        st.success(f"Bem-vindo, **{alvo}**! (outcome={motivo})")
        st.balloons()
    else:
        df = fetch_recent(limit=400)
        janela_df = df[df["ts"] >= (t0 - timedelta(seconds=2))]
        ult = janela_df[janela_df["target_user"] == alvo].head(1)
        if not ult.empty:
            u = ult.iloc[0]
            st.error(f"Última tentativa para **{alvo}**: {u['user_name']} → {u['outcome']} (conf={u.get('confidence',0):.0f})")
        else:
            st.error("Nenhuma tentativa registrada durante a janela.")
else:
    st.info("Selecione a conta e clique em **Validar por Face**. Em paralelo, rode o `recognize.py`.")
