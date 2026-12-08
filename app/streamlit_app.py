"""pms-ai-lab demo: Listings | Ask your portfolio | Recommendations.

Run:  .venv\\Scripts\\streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from pmsai.config import llm_settings
from pmsai.llm import Llm

st.set_page_config(page_title="pms-ai-lab", layout="wide")

LANDLORDS = {"Landlord A (800 tenants)": "c28b2aa8-e123-5ca6-8719-fc30f3e69f5f",
             "Landlord B (400 tenants)": "6fade960-a08f-560d-b1d5-8c0d593b30ff",
             "Landlord C (150 tenants)": "543661ef-253d-578d-92f1-4d0b8c55420c"}


@st.cache_resource
def get_llm(provider: str):
    try:
        llm = Llm(llm_settings(provider))
        llm.client.models.list()  # reachability check
        return llm, None
    except Exception as error:
        return None, f"{provider} not reachable ({error.__class__.__name__}); running without the LLM"


with st.sidebar:
    st.header("pms-ai-lab")
    provider = st.selectbox("LLM provider", ["lmstudio", "ollama", "openai"], index=0)
    llm, llm_problem = get_llm(provider)
    if llm:
        st.success(f"LLM: {llm.name}")
    else:
        st.warning(llm_problem)
    st.divider()
    landlord_label = st.selectbox("Signed in as (synthetic)", list(LANDLORDS))
    landlord = LANDLORDS[landlord_label]
    st.caption("Portfolio data is synthetic (BaleBeyt's generator). Every portfolio query runs as a read-only "
               "database role with row-level security scoped to this landlord.")

tab_listings, tab_ask, tab_recs = st.tabs(["Listings", "Ask your portfolio", "Recommendations"])

# --------------------------------------------------------------------------- Listings
with tab_listings:
    from pmsai.listings import search as listing_search
    from pmsai.listings.similar import similar

    st.subheader("Find a place in Amsterdam")
    st.caption("The LLM turns your request into checked filters; PostgreSQL + pgvector (HNSW) does a filtered "
               "semantic search; the LLM explains each result using only that listing's data.")
    query = st.text_input("Describe what you want",
                          "Quiet apartment in De Pijp for 2 people under 200 euros with a washer")
    if st.button("Search", type="primary") and query.strip():
        with st.spinner("Parsing the request, searching, writing explanations…"):
            st.session_state["listing_result"] = listing_search.run(query, llm)
    result = st.session_state.get("listing_result")
    if result:
        with st.expander("Filters the LLM extracted (validated against the data)", expanded=True):
            st.json(result["filters"])
            for w in result["warnings"]:
                st.warning(w)
        explanations = {e["listing_id"]: e for e in result["explanations"]}
        if not result["results"]:
            st.info("No listing matches every filter. Try removing one.")
        for row in result["results"]:
            e = explanations.get(str(row["listing_id"]), {})
            price = "price not published" if row["price_eur"] is None else f"€{float(row['price_eur']):.0f}/night"
            rating = "no rating" if row["review_scores_rating"] is None else f"★ {float(row['review_scores_rating']):.2f}"
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                c1.markdown(f"**{row['name']}**  \n{row['room_type']} · {row['neighbourhood']} · sleeps "
                            f"{row['accommodates']} · {price} · {rating}")
                c1.write(e.get("explanation", ""))
                if e and not e.get("grounded"):
                    c1.caption(f"⚠ explanation mentions numbers not in the data: {e.get('unsupported_numbers')}")
                c2.metric("similarity", f"{row['similarity']:.2f}")
                c2.link_button("Open on Airbnb", row["listing_url"])
                if c2.button("More like this", key=f"sim{row['listing_id']}"):
                    st.session_state["similar_to"] = (row["listing_id"], row["name"])
        if st.session_state.get("similar_to"):
            lid, name = st.session_state["similar_to"]
            st.markdown(f"#### More like *{name}*")
            st.caption("Hybrid of content similarity (embeddings) and co-review similarity (item-kNN).")
            st.dataframe(pd.DataFrame(similar(lid)), hide_index=True, width="stretch")
    st.caption("Listing data: Inside Airbnb (insideairbnb.com), Amsterdam snapshot of 16 September 2026, "
               "CC BY 4.0. Modified: cleaned, subset of columns, embedded.")

# --------------------------------------------------------------------------- Ask your portfolio
with tab_ask:
    from pmsai.portfolio.text2sql import ask

    st.subheader("Ask your portfolio")
    st.caption("Plain-language questions → SQL over safe views → a short answer with the numbers. "
               "Only a single SELECT on the ai.* views can run.")
    examples = ["How many tenants are currently overdue on rent?", "Show rent collected per month in 2026.",
                "What is my room occupancy rate as a percentage?", "What are my total expenses by category this year?",
                "Which active leases end in the next 30 days? Show tenant and end date."]
    pick = st.selectbox("Examples", ["(type your own)"] + examples)
    question = st.text_input("Question", "" if pick == "(type your own)" else pick)
    style = st.radio("Prompt", ["schema_examples", "zero_shot"], horizontal=True,
                     help="schema_examples adds column meanings, business rules and worked examples")
    if st.button("Ask", type="primary", disabled=llm is None) and question.strip():
        with st.spinner("Writing SQL, checking it, running it read-only…"):
            st.session_state["answer"] = ask(llm, question, landlord, style=style)
    answer = st.session_state.get("answer")
    if answer:
        if answer.error:
            st.error(f"{answer.error_kind}: {answer.error}")
        else:
            st.success(answer.answer)
            if answer.answer_source == "readout":
                st.caption(f"The model's wording had numbers not in the result ({', '.join(answer.unsupported_numbers)}), "
                           "so this is a plain readout of the rows.")
        if answer.sql:
            st.markdown("**SQL used**")
            st.code(answer.result.sql if answer.result else answer.sql, language="sql")
            for r in answer.rewrites:
                st.caption(f"guard: {r}")
        if answer.result is not None:
            df = pd.DataFrame(answer.result.rows, columns=answer.result.columns)
            st.dataframe(df, hide_index=True, width="stretch")
            if answer.result.truncated:
                st.caption("Showing the first 200 rows.")
            numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            labels = [c for c in df.columns if c not in numeric]
            if 2 <= len(df) <= 60 and len(numeric) >= 1 and len(labels) >= 1:
                x, y = labels[0], numeric[0]
                is_time = pd.to_datetime(df[x], errors="coerce").notna().all()
                chart = (alt.Chart(df).mark_line(point=True) if is_time else alt.Chart(df).mark_bar()).encode(
                    x=alt.X(f"{x}:{'T' if is_time else 'N'}", sort=None), y=f"{y}:Q", tooltip=list(df.columns))
                st.altair_chart(chart, width="stretch")

# --------------------------------------------------------------------------- Recommendations
with tab_recs:
    from pmsai.actions import candidates
    from pmsai.actions.explain import explain

    st.subheader("Next best actions")
    st.caption("Candidates come from clear rules; a late-payment model (payment history only, no personal "
               "attributes) adds proactive reminders. Priority = type weight × urgency × (1 + log10(1 + "
               "impact/1000)). Drafts are suggestions: **nothing is ever sent from this app.**")

    @st.cache_data(ttl=600, show_spinner=False)
    def load_actions(landlord_id: str):
        acts = candidates.recommend(landlord_id)
        return acts

    with st.spinner("Scanning leases, payments, rooms and issues…"):
        actions = load_actions(landlord)
    counts = pd.Series([a.action_type for a in actions]).value_counts()
    st.write(" · ".join(f"{candidates.TYPE_LABEL[t]}: **{n}**" for t, n in counts.items()))
    types = st.multiselect("Show", list(candidates.TYPE_LABEL), default=list(candidates.TYPE_LABEL),
                           format_func=lambda t: candidates.TYPE_LABEL[t])
    shown = [a for a in actions if a.action_type in types][:50]
    table = pd.DataFrame([{"#": i + 1, "action": a.label, "about": a.subject, "priority": a.priority,
                           "urgency": round(a.urgency, 2), "impact ETB": round(a.impact_etb),
                           "late probability": a.model.get("late_probability")} for i, a in enumerate(shown)])
    st.dataframe(table, hide_index=True, width="stretch")
    if shown:
        idx = st.number_input("Open action #", 1, len(shown), 1) - 1
        a = shown[idx]
        st.markdown(f"#### {a.label}: {a.subject}")
        st.caption(f"Rule: {candidates.RULES[a.action_type]}")
        c1, c2 = st.columns(2)
        c1.markdown("**Facts**")
        c1.json(a.facts)
        if a.model:
            c1.markdown("**Why the model flags it** (logistic-regression reason codes)")
            c1.json(a.model)
        key = f"exp-{landlord}-{a.action_type}-{a.subject}"
        if c2.button("Explain and draft", disabled=llm is None):
            with st.spinner("Writing a grounded explanation…"):
                st.session_state[key] = explain(llm, a)
        out = st.session_state.get(key)
        if out:
            checks = out.get("checks", {})
            shown_out = out.get("fallback", out)
            c2.markdown("**Why now**")
            c2.write(shown_out["reason"])
            c2.caption(f"Fields cited: {out.get('cited_fields')} · fields real: {checks.get('fields_ok')} · "
                       f"numbers grounded: {checks.get('numbers_ok')}"
                       + (" · showing the grounded template instead" if "fallback" in out else ""))
            if shown_out.get("message"):
                c2.markdown("**Draft message** (edit, then copy into your own channel)")
                c2.text_area("Draft", shown_out["message"], height=180, label_visibility="collapsed")
