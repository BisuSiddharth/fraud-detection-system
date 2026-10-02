import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Fraud detection: protect without punishing", layout="wide")

DATA = Path(__file__).parent / "data"


@st.cache_data
def load():
    demo = pd.read_csv(DATA / "demo.csv", parse_dates=["trans_time"])
    sweep = pd.read_csv(DATA / "sweep.csv")
    fair_gender = pd.read_csv(DATA / "fair_gender.csv")
    fair_age = pd.read_csv(DATA / "fair_age.csv")
    meta = json.load(open(DATA / "meta.json"))
    return demo, sweep, fair_gender, fair_age, meta


try:
    demo, sweep, fair_gender, fair_age, meta = load()
except FileNotFoundError as e:
    st.error(f"Missing data file: {e.filename}. Put the five files in the 'data' folder next to app.py.")
    st.stop()

CONF, BLOCK, HPC = meta["confirm_thr"], meta["block_thr"], meta["honest_per_card"]


def tier(p, conf=CONF):
    return "block" if p >= BLOCK else "confirm" if p >= conf else "approve"


demo["tier"] = demo["prob"].apply(tier)
demo["merchant"] = demo["merchant"].str.replace("fraud_", "", regex=False)

FAIR_COLS = {
    "transactions": "Transactions",
    "fraud_rate_%": "Fraud rate %",
    "fraud_caught_%": "Fraud caught %",
    "honest_blocked_%": "Honest blocked %",
    "honest_disturbed_%": "Honest disturbed %",
    "age_group": "Age group",
    "gender": "Gender",
}

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("Fraud detection that protects people without punishing the innocent")
st.caption(
    "Demo on real transactions from a simulated dataset (Sparkov). The demo set is 30% fraud "
    "so you can see interesting cases; the real fraud rate is about 0.4%."
)

t1, t2, t3, t4 = st.tabs(
    ["Transaction checker", "Threshold tradeoff", "Fairness audit", "Trusted contact"]
)

# ------------------------------------------------------------------
# Tab 1: Transaction checker
# ------------------------------------------------------------------
with t1:
    c1, c2 = st.columns([1, 2])

    with c1:
        want = st.radio(
            "Show me a transaction that was",
            ["any", "approved", "confirm", "block"],
            index=3,
            horizontal=True,
        )
        pool = demo if want == "any" else demo[demo.tier == ("approve" if want == "approved" else want)]
        pool = pool.reset_index(drop=True)

        key = f"idx_{want}"
        if key not in st.session_state:
            st.session_state[key] = 0
        if st.button("Next transaction"):
            st.session_state[key] = int(np.random.randint(len(pool)))
        r = pool.iloc[min(st.session_state[key], len(pool) - 1)]

        st.metric("Amount", f"${r.amt:,.2f}")
        st.write(
            f"**Merchant:** {r.merchant}  \n"
            f"**Category:** {r.category.replace('_', ' ')}  \n"
            f"**Time:** {r.trans_time:%d %b %Y, %I:%M %p}"
        )

    with c2:
        label = {
            "approve": "✅ Approved",
            "confirm": "🟡 Ask the customer to confirm",
            "block": "🔴 Blocked",
        }[r.tier]
        st.subheader(label)
        st.progress(float(min(max(r.prob, 0.0), 1.0)), text=f"Model risk score: {r.prob:.3f}")

        if r.tier == "approve":
            st.write("Nothing unusual for this card.")
        else:
            st.write("**Flagged because:**")
            for s in str(r.reasons).split(" | "):
                st.write(f"- {s}")
            st.caption("These are the signals the model reacted to, not proof of fraud.")

        if st.checkbox("Reveal what actually happened", key=f"reveal_{want}_{st.session_state[key]}"):
            if r.is_fraud:
                st.write("This transaction **was fraud**.")
            else:
                st.write("This transaction was **genuine**.")

# ------------------------------------------------------------------
# Tab 2: Threshold tradeoff
# ------------------------------------------------------------------
with t2:
    st.write(
        "Lower the confirm threshold to catch more fraud, and more honest customers get a prompt. "
        "The block threshold stays fixed."
    )
    max_thr = float(round(BLOCK - 0.01, 2))
    thr = st.slider("Confirm threshold", 0.05, max_thr, float(min(round(CONF, 2), max_thr)), 0.01)

    fr, ok = demo[demo.is_fraud == 1], demo[demo.is_fraud == 0]
    recall = (fr.prob >= thr).mean() * 100
    fpr = (ok.prob >= thr).mean()

    a, b, c = st.columns(3)
    a.metric("Fraud caught or challenged", f"{recall:.1f}%")
    b.metric("Honest transactions disturbed", f"{fpr * 100:.2f}%")
    c.metric("Prompts per card, ~6 months", f"{fpr * HPC:.1f}")

    st.caption(
        "The slider is estimated from 300 fraud and 700 honest demo rows, so small differences are noise. "
        "The table below is computed on the full test set."
    )
    st.subheader("Full test-set results")
    st.dataframe(sweep, hide_index=True)

# ------------------------------------------------------------------
# Tab 3: Fairness audit
# ------------------------------------------------------------------
with t3:
    st.write(
        "The model never sees age or gender. After training, we check whether groups are treated "
        "differently, using the chosen thresholds on the untouched test set."
    )

    st.subheader("By age group")
    st.dataframe(fair_age.rename(columns=FAIR_COLS), hide_index=True)
    st.write(
        "Seniors (65+) have the highest fraud rate, are caught about as often as other groups, "
        "and are hard-blocked least often. The under-25 group has few fraud cases, so its numbers are noisy."
    )

    st.subheader("By gender")
    st.dataframe(fair_gender.rename(columns=FAIR_COLS), hide_index=True)
    st.warning(
        "**Open gap:** women's fraud is caught less often than men's, and women's honest transactions "
        "are flagged more often. The gap is broad across many cards, not driven by a few. It comes mostly "
        "from small, daytime charges that look normal. Three feature iterations and threshold changes "
        "narrowed it but did not close it. This is a finding about simulated data, not about real customers."
    )

# ------------------------------------------------------------------
# Tab 4: Trusted contact
# ------------------------------------------------------------------
with t4:
    st.write(
        "Customers can opt in to alert a trusted person about high-risk payments. "
        "The alert shows only the amount and merchant, and the payment never waits for the contact's reply."
    )
    on = st.toggle("Trusted-contact alerts on (simulated)", value=True)

    sen = demo[
        (demo.age_group == "65+")
        & ((demo.tier == "block") | ((demo.tier == "confirm") & (demo.amt >= 300)))
    ]
    st.write(f"{len(sen)} demo transactions on 65+ cards would trigger an alert.")

    if on and len(sen):
        if st.button("Show another alert") or "alert_row" not in st.session_state:
            st.session_state.alert_row = int(np.random.randint(len(sen)))
        a = sen.iloc[min(st.session_state.alert_row, len(sen) - 1)]
        st.info(
            f"📱 **To your trusted contact:** A payment of **${a.amt:,.2f}** at **{a.merchant}** "
            f"was {'blocked' if a.tier == 'block' else 'flagged'} on the account you help protect. "
            "No action is required."
        )
        st.caption(
            "Test-set simulation: alerts covered about 90% of senior fraud, "
            "and 78% of alerts were real fraud."
        )