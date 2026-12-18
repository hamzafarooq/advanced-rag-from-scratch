"""A ReAct router (chapter 7.6), adapted from the multi-agent-course Module 4 ReAct demo.

The one-shot router makes one decision and retrieves once. The ReAct loop repeats:

    Thought      what do I still need?
    Action       call one tool
    Observation  the tool's raw result, fed back to the model

until it can give a Final Answer.
"""

from __future__ import annotations

import re

from agentic_router import FILINGS, format_passages, passages_from, search, search_web
import ingest
from llm import ANSWER_MODEL, chat

MAX_STEPS = 10


def make_tools(qdrant, encoder):
    def search_10k(query):
        companies = [c for c in FILINGS if c.lower() in query.lower()]
        if len(companies) != 1:
            return "Error: name exactly one company (Uber or Lyft) in each search."
        company = companies[0]
        years = [int(y) for y in re.findall(r"\b(20\d\d)\b", query)]
        year = max(years) if years else None
        if year and year not in FILINGS[company]:
            return (f"There is no {company} 10-K for fiscal {year} in the collection. "
                    f"Available fiscal years: {FILINGS[company]}. A later 10-K also reports "
                    f"the two prior years.")
        hits = search(qdrant, encoder, ingest.FILINGS_10K, query, k=6, company=company, fiscal_year=year)
        return format_passages(passages_from(hits)) or "No matching passages."

    def search_openai_docs(query):
        return format_passages(passages_from(search(qdrant, encoder, ingest.OPENAI_DOCS, query, k=4)))

    def web(query):
        return format_passages(search_web(query))

    def calculator(expression):
        if not re.fullmatch(r"[\d\s.+\-*/()%]+", expression):
            return "Error: use only numbers and + - * / ( ) %."
        try:
            return str(eval(expression, {"__builtins__": {}}))
        except Exception as err:
            return f"Error: {err}"

    return {
        "search_10k": (search_10k, "Search the 10-K filings (Uber fiscal 2021; Lyft fiscal 2020-2022). "
                                   "One fact per call, with ONE company, the fiscal year, and a few key "
                                   "words, for example 'Lyft 2022 total revenue'."),
        "search_openai_docs": (search_openai_docs, "Search OpenAI's guide to building agents."),
        "search_web": (web, "Search the web for current or external information."),
        "calculator": (calculator, "Evaluate arithmetic, for example (4095135 - 2364681) / 2364681 * 100"),
    }


SYSTEM = """\
You answer questions by reasoning step by step and calling tools.

Tools:
{tools}

Reply in exactly one of these two formats:

Thought: <what you need next>
Action: <one tool name>
Action Input: <the tool's input>

or, when you have what you need:

Thought: <your final reasoning>
Final Answer: <the answer>

Rules:
- One action per reply. Never write an Observation yourself.
- Split multi-part questions into separate focused searches.
- Use the calculator for all arithmetic, with exact figures from the financial
  statements rather than rounded figures from the narrative.
- State only facts and figures that appear in an Observation, and say which
  source each came from. If the sources do not contain something, say so.
- If an Observation lacks what you need, search again with different wording
  before concluding the information is not there."""


def parse(reply):
    final = re.search(r"Final Answer:\s*(.*)", reply, re.DOTALL)
    if final:
        return "final", final.group(1).strip(), None
    action = re.search(r"Action:\s*(.+)", reply)
    action_input = re.search(r"Action Input:\s*(.*)", reply, re.DOTALL)
    if action and action_input:
        return "action", action.group(1).strip(), action_input.group(1).strip()
    return "error", "Reply with Thought/Action/Action Input or Thought/Final Answer.", None


REPEAT_NOTE = ("Note: this search returned no passage you have not already seen. Try different "
               "words or another tool, or answer with what you have and say what is missing.\n\n")


def passages_in(observation):
    return {p.strip() for p in re.split(r"(?m)^\[\d+\] ", observation) if p.strip()}


def react(question, tools, model=ANSWER_MODEL, usage=None, max_steps=MAX_STEPS, repeat_guard=True):
    described = "\n".join(f"- {name}: {desc}" for name, (_, desc) in tools.items())
    messages = [{"role": "system", "content": SYSTEM.format(tools=described)},
                {"role": "user", "content": f"Question: {question}"}]
    trace, used_tool, seen = [], False, set()
    for step in range(1, max_steps + 1):
        reply = chat(messages, model, usage).split("Observation:")[0].strip()
        messages.append({"role": "assistant", "content": reply})
        kind, a, b = parse(reply)
        if kind == "final" and used_tool:
            trace.append({"step": step, "final": a})
            return {"answer": a, "steps": step, "trace": trace}
        if kind == "final":
            observation = "Call a tool before giving a Final Answer."
        elif kind == "error":
            observation = a
        elif a not in tools:
            observation = f"Unknown tool '{a}'. Choose from: {', '.join(tools)}"
        else:
            used_tool = True
            observation = tools[a][0](b)[:12000]
            found = passages_in(observation)
            searched = a.startswith("search") and not observation.startswith("Error")
            if repeat_guard and searched and found and found <= seen:
                observation = REPEAT_NOTE + observation
            seen |= found
        trace.append({"step": step, "reply": reply, "observation": observation[:500]})
        messages.append({"role": "user", "content": f"Observation: {observation}"})
    return {"answer": "Stopped: no final answer within the step limit.", "steps": max_steps, "trace": trace}


def check_answer(answer, gold):
    text = answer.replace("**", "").replace("\\$", "$")
    return [(f["fact"], sum(bool(re.search(p, text)) for p in f["accept"]) >= f.get("min", 1))
            for f in gold["key_facts"]]
