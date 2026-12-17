# Research Paper Co-Pilot (LangChain + LangGraph)

A multi-agent system that takes a research topic and produces a literature
comparison matrix, research gaps, and a cited "Related Work" draft that is
self-critiqued and revised.

## Architecture
```
START -> plan -> search -> (parallel) summarize_paper x N -> synthesize -> draft -> critic
                                                                   ^                 |
                                                                   +-- score < 8 ----+
```
- **plan**: LLM generates 3 diverse search queries
- **search**: pulls papers from arXiv + OpenAlex (free, no keys), dedupes
- **summarize_paper**: map-reduce fan-out using LangGraph `Send`, structured output
- **synthesize**: finds gaps and contradictions
- **draft / critic**: reflection loop, max 2 revisions

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # add your free key (Groq or Gemini)
streamlit run app.py
```
Free keys: https://console.groq.com  or  https://aistudio.google.com

## Evaluation ideas (for your resume)
- Citation validity: % of [n] citations that map to real retrieved papers
- Gap quality: compare against gaps listed in a survey paper on the same topic
- Critic score before vs after revision loop
