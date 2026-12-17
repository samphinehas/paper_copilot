"""LangGraph workflow:
plan -> search -> [parallel summarize per paper] -> synthesize -> draft -> critic -> (loop or end)
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from llm import ask_structured, get_llm
from sources import dedupe, search_arxiv, search_openalex

MAX_REVISIONS = 2


# ---------- structured output schemas ----------
class Queries(BaseModel):
    queries: list[str] = Field(description="3 distinct academic search queries")


class PaperSummary(BaseModel):
    problem: str = Field(description="Problem addressed, one sentence")
    method: str = Field(description="Core method or approach, one sentence")
    dataset: str = Field(description="Dataset(s) used, or 'Not stated'")
    results: str = Field(description="Key result, one sentence")
    limitations: str = Field(description="Limitations, or 'Not stated'")


class Critique(BaseModel):
    score: int = Field(description="Quality score 1-10")
    feedback: str = Field(description="Specific fixes needed")


# ---------- state ----------
class State(TypedDict, total=False):
    topic: str
    max_papers: int
    queries: list[str]
    papers: list[dict]
    summaries: Annotated[list[dict], operator.add]  # parallel nodes append here
    gaps: str
    review: str
    critique: dict
    revisions: int


# ---------- nodes ----------
def plan(state: State):
    out = ask_structured(
        Queries,
        f"Generate 3 distinct search queries to find key academic papers on: "
        f"{state['topic']}. Cover core methods, applications, and surveys.",
    )
    return {"queries": out.queries, "revisions": 0, "summaries": []}


def search(state: State):
    found = []
    for q in state["queries"]:
        found += search_arxiv(q, 4) + search_openalex(q, 3)
    papers = dedupe(found)[: state.get("max_papers", 8)]
    return {"papers": papers}


def fan_out(state: State):
    return [Send("summarize_paper", {"paper": p}) for p in state["papers"]]


def summarize_paper(payload: dict):
    p = payload["paper"]
    s = ask_structured(
        PaperSummary,
        f"Extract structured info from this abstract.\n\nTitle: {p['title']}\n"
        f"Abstract: {p['abstract']}",
    )
    return {"summaries": [{**p, **s.model_dump()}]}


def synthesize(state: State):
    rows = "\n".join(
        f"- {s['title']} ({s['year']}): problem={s['problem']}; "
        f"method={s['method']}; limitations={s['limitations']}"
        for s in state["summaries"]
    )
    resp = get_llm().invoke([
        SystemMessage(content="You are a careful research analyst."),
        HumanMessage(content=(
            f"Topic: {state['topic']}\nPapers:\n{rows}\n\n"
            "List 4-5 concrete research gaps and any contradictions between "
            "papers. Use short bullet points. Only use what the papers say."
        )),
    ])
    return {"gaps": resp.content}


def draft(state: State):
    numbered = "\n".join(
        f"[{i+1}] {s['title']} ({s['year']}). Method: {s['method']}. "
        f"Result: {s['results']}"
        for i, s in enumerate(state["summaries"])
    )
    fb = state.get("critique", {}).get("feedback", "")
    prev = state.get("review", "")
    revise = f"\n\nPrevious draft:\n{prev}\n\nFix this feedback:\n{fb}" if fb else ""
    resp = get_llm().invoke(
        f"Write a 3-4 paragraph 'Related Work' section on '{state['topic']}' in "
        f"academic style. Cite papers ONLY as [n] using the list below; do not "
        f"invent facts or citations. Group papers by theme.\n\n{numbered}\n\n"
        f"Identified gaps:\n{state['gaps']}{revise}"
    )
    return {"review": resp.content, "revisions": state.get("revisions", 0) + 1}


def critic(state: State):
    c = ask_structured(
        Critique,
        "Grade this Related Work section 1-10 for: coherence, correct [n] "
        "citation use, no unsupported claims, thematic grouping. "
        f"Max paper number is {len(state['summaries'])}.\n\n{state['review']}",
    )
    return {"critique": c.model_dump()}


def route_after_critic(state: State):
    if state["critique"]["score"] >= 8 or state["revisions"] > MAX_REVISIONS:
        return END
    return "draft"


# ---------- build ----------
def build_graph():
    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("search", search)
    g.add_node("summarize_paper", summarize_paper)
    g.add_node("synthesize", synthesize)
    g.add_node("draft", draft)
    g.add_node("critic", critic)

    g.add_edge(START, "plan")
    g.add_edge("plan", "search")
    g.add_conditional_edges("search", fan_out, ["summarize_paper"])
    g.add_edge("summarize_paper", "synthesize")
    g.add_edge("synthesize", "draft")
    g.add_edge("draft", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"draft": "draft", END: END})
    return g.compile()
