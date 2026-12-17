import pandas as pd
import streamlit as st

from graph import build_graph

st.set_page_config(page_title="Research Paper Co-Pilot", layout="wide")
st.title("📚 Research Paper Co-Pilot")
st.caption("LangGraph multi-agent literature review: search, summarize, compare, find gaps, draft, self-critique")

topic = st.text_input("Research topic", placeholder="e.g. retrieval augmented generation evaluation")
n = st.slider("Number of papers", 4, 12, 8)

if st.button("Run", type="primary") and topic:
    app = build_graph()
    state = {"topic": topic, "max_papers": n}
    status = st.status("Running agents...", expanded=True)
    for update in app.stream({"topic": topic, "max_papers": n}, stream_mode="updates"):
        for node, out in update.items():
            status.write(f"✅ **{node}** finished")
            state.update({k: v for k, v in out.items() if k != "summaries"})
            if "summaries" in out:
                state.setdefault("summaries", []).extend(out["summaries"])
    status.update(label="Done", state="complete")

    t1, t2, t3, t4 = st.tabs(["Comparison matrix", "Research gaps", "Related work", "Quality check"])
    with t1:
        df = pd.DataFrame(state["summaries"])[
            ["title", "year", "problem", "method", "dataset", "results", "limitations", "url", "source"]
        ]
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "comparison.csv")
    with t2:
        st.markdown(state["gaps"])
    with t3:
        st.markdown(state["review"])
        st.markdown("**References**")
        for i, s in enumerate(state["summaries"], 1):
            st.markdown(f"[{i}] {s['title']} ({s['year']}) — {s['url']}")
    with t4:
        c = state["critique"]
        st.metric("Critic score", f"{c['score']}/10")
        st.write(c["feedback"])
        st.caption(f"Drafts written: {state['revisions']}")
