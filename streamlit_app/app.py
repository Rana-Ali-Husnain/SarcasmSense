import json
import pandas as pd
import streamlit as st
import infer

st.set_page_config(page_title="SarcasmSense", page_icon="🗞️", layout="wide")


@st.cache_resource
def get_models():
    return infer.load()


@st.cache_data
def get_json(name):
    return json.load(open(infer.DATA / name, encoding="utf-8"))


models, stoi, max_len = get_models()
metrics, examples = get_json("metrics.json"), get_json("web_examples.json")

st.title("🗞️ SarcasmSense")
st.caption("Detecting verbal irony in news headlines: Basic RNN vs. LSTM (both trained from scratch in PyTorch).")

# ---------------- try it ----------------
st.header("Try it")
samples = ["(type my own)"] + [f"{e['headline']}" for e in examples]
choice = st.selectbox("Pick a real test-set headline or write your own", samples)
text = st.text_area("Headline", value="" if choice == samples[0] else choice, height=80)
if st.button("Compare models", type="primary") and text.strip():
    probs = infer.predict(text, models, stoi, max_len)
    c1, c2 = st.columns(2)
    for col, key, title in [(c1, "rnn", "Basic RNN"), (c2, "lstm", "LSTM")]:
        p = probs[key]
        with col:
            st.subheader(title)
            st.metric("Prediction", "Sarcastic" if p >= 0.5 else "Genuine", f"P(sarcastic) = {p*100:.1f}%", delta_color="off")
            st.progress(min(max(p, 0.0), 1.0))

# ---------------- results ----------------
st.header("Held-out test results")
st.caption(f"{metrics['test_size']} test headlines, never used for training or model selection.")
rows = [{"Model": "Basic RNN" if n == "rnn" else "LSTM", "Accuracy": metrics[n]["accuracy"], "Precision": metrics[n]["precision"],
         "Recall": metrics[n]["recall"], "F1": metrics[n]["f1"], "Parameters": metrics[n]["params"], "Best epoch": metrics[n]["best_epoch"]}
        for n in ["rnn", "lstm"]]
st.dataframe(pd.DataFrame(rows).style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Parameters": "{:,}"}),
             hide_index=True, use_container_width=True)
a, b = st.columns(2)
a.image(str(infer.DATA / "training_curves.png"), caption="Training / validation loss and accuracy")
b.image(str(infer.DATA / "confusion_matrices.png"), caption="Confusion matrices (test set)")
st.image(str(infer.DATA / "accuracy_by_length.png"), caption="Accuracy by headline length", width=480)

# ---------------- examples ----------------
st.header("Real test-set predictions")
labels = {"both_correct": "Both correct", "lstm_only": "Only LSTM correct", "rnn_only": "Only RNN correct", "both_wrong": "Both wrong"}
for tab, (cat, name) in zip(st.tabs(list(labels.values())), labels.items()):
    with tab:
        df = pd.DataFrame([e for e in examples if e["category"] == cat])
        if df.empty:
            st.info("No examples in this category.")
            continue
        df["true"] = df["label"].map({1: "sarcastic", 0: "genuine"})
        st.dataframe(df[["headline", "true", "p_rnn", "p_lstm", "note"]].rename(
            columns={"p_rnn": "RNN P(sarc)", "p_lstm": "LSTM P(sarc)", "note": "why"}), hide_index=True, use_container_width=True)
# ---------------- footer: project links (icons) ----------------
LINKS = {
    "YouTube": "https://youtu.be/LNJfwhfRZpg",
    "GitHub": "https://github.com/Rana-Ali-Husnain/SarcasmSense",
    "LinkedIn": "https://lnkd.in/p/dRWUNF_J",
    "Presentation": "https://docs.google.com/presentation/d/1S01yVJiopRbJ1vkt-pavm2qCaPk4MQ4y/edit?usp=sharing&ouid=109821129166928634241&rtpof=true&sd=true",
}
BADGES = {  # (label, text, colour, logo)
    "YouTube": ("YouTube", "Watch", "FF0000", "youtube"),
    "GitHub": ("GitHub", "Code", "181717", "github"),
    "LinkedIn": ("LinkedIn", "Post", "0A66C2", "linkedin"),
    "Presentation": ("Presentation", "Slides", "4285F4", "googledrive"),
}
st.divider()
st.subheader("Project links")
icons = ""
for key, url in LINKS.items():
    if url.strip():  # empty link = icon hidden, so no dead buttons
        label, text_, color, logo = BADGES[key]
        img = f"https://img.shields.io/badge/{label}-{text_}-{color}?style=for-the-badge&logo={logo}&logoColor=white"
        icons += f'<a href="{url}" target="_blank" style="margin-right:10px"><img src="{img}" alt="{label}"></a>'
if icons:
    st.markdown(icons, unsafe_allow_html=True)
st.caption("Rana Ali Husnain | SU92-BSCSM-F23-122 | Deep Learning")
