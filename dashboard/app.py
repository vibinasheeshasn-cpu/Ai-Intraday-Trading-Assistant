import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Intraday Trading Assistant", layout="wide")
st.title("AI Intraday Trading Assistant")
st.caption("Paper-trading-only research dashboard. Not investment advice.")
url = os.getenv("API_BASE_URL", "http://localhost:8000")
limit = st.sidebar.slider("Universe scan size", 1, 1500, 100)
if st.button("Run scan", type="primary"):
    try:
        data = requests.get(
            f"{url}/api/v1/recommendations", params={"limit": limit}, timeout=90
        ).json()
        picks = data["recommendations"]
        if not picks:
            st.info(data["message"])
        else:
            table = pd.DataFrame(picks)
            cols = st.columns(3)
            cols[0].metric("Recommendations", len(table))
            cols[1].metric("Mean confidence", f"{table.probability.mean():.0%}")
            cols[2].metric("Best score", f"{table.score.max():.2f}")
            st.dataframe(
                table[
                    [
                        "symbol",
                        "action",
                        "probability",
                        "entry",
                        "stop_loss",
                        "target",
                        "quantity",
                        "score",
                        "reasons",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
    except requests.RequestException as exc:
        st.error(f"API unavailable: {exc}")
st.subheader("Paper trades")
try:
    trades = requests.get(f"{url}/api/v1/paper-orders", timeout=5).json()
    table = pd.DataFrame(trades)
    if table.empty:
        st.caption("No paper trades yet.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        if "realized_pnl" in table:
            st.metric("Realised P&L", f"₹{table.realized_pnl.fillna(0).sum():,.2f}")
except requests.RequestException:
    st.caption("Start the API to view trades.")
