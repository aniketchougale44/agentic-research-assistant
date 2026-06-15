"""
LangGraph agent definition.

Graph structure:

    [agent] --(tool calls?)--> [tools] --> [agent]   (ReAct loop)
       |
       v (no more tool calls, draft answer ready)
    [critic] --(needs revision?)--> [agent]  (loop back with feedback)
       |
       v (approved)
    [END]

The "agent" node is the Researcher: it reasons, calls tools, and drafts an answer.
The "critic" node reviews the draft against the original question and either
approves it or sends feedback for the agent to revise.
"""

import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent.tools import ALL_TOOLS
from agent.memory import retrieve_long_term_memory

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_ITERATIONS = int(os.getenv("MAX_AGENT_ITERATIONS", 6))
CRITIC_MAX_RETRIES = int(os.getenv("CRITIC_MAX_RETRIES", 2))


# ── State definition ──────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    critic_feedback: str | None
    critic_retries: int
    final_answer: str | None


# ── LLMs ──────────────────────────────────────────────────────────────────────

researcher_llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0).bind_tools(ALL_TOOLS)
critic_llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)

RESEARCHER_SYSTEM_PROMPT = """You are a research assistant. Use the available tools
(web_search, wikipedia_lookup, knowledge_base_search) to gather information before answering.

- Use web_search for current/recent information.
- Use wikipedia_lookup for established facts and background.
- Use knowledge_base_search to check the user's own documents.

Once you have enough information, provide a clear, well-cited answer.
If you receive feedback from a critic, revise your answer to address it directly."""

CRITIC_SYSTEM_PROMPT = """You are a critical reviewer. You will be given the original
question and a draft answer. Check for:
  - Factual accuracy and whether claims are supported by the gathered information
  - Completeness — does it fully answer the question?
  - Hallucination — any claims that aren't backed by tool results?

Respond with EXACTLY one of:
  "APPROVED" — if the answer is good as-is
  "REVISE: <specific feedback>" — if it needs improvement, explain what's wrong
"""


# ── Nodes ─────────────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> dict:
    """Researcher node: reasons and calls tools, or drafts an answer."""
    messages = state["messages"]

    # On first call, inject long-term memory context + system prompt
    if len(messages) == 1:
        long_term = retrieve_long_term_memory(state["question"], top_k=3)
        memory_context = ""
        if long_term:
            memory_context = "\n\nRelevant context from past sessions:\n" + "\n".join(f"- {m}" for m in long_term)

        system = SystemMessage(content=RESEARCHER_SYSTEM_PROMPT + memory_context)
        messages = [system] + messages

    # If critic gave feedback, append it as a system message
    if state.get("critic_feedback"):
        messages = messages + [SystemMessage(content=f"Critic feedback — please revise: {state['critic_feedback']}")]

    response = researcher_llm.invoke(messages)
    return {"messages": [response]}


def critic_node(state: AgentState) -> dict:
    """Critic node: reviews the draft answer."""
    draft_answer = state["messages"][-1].content
    question = state["question"]

    review_prompt = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Original question: {question}\n\nDraft answer: {draft_answer}"),
    ]
    review = critic_llm.invoke(review_prompt)
    verdict = review.content.strip()

    if verdict.upper().startswith("APPROVED"):
        return {
            "final_answer": draft_answer,
            "critic_feedback": None,
            "critic_retries": state.get("critic_retries", 0),
        }

    feedback = verdict.split(":", 1)[-1].strip() if ":" in verdict else verdict
    return {
        "final_answer": None,
        "critic_feedback": feedback,
        "critic_retries": state.get("critic_retries", 0) + 1,
    }

# ── Routing logic ────────────────────────────────────────────────────────────

def should_continue_to_tools(state: AgentState) -> str:
    """After agent node: if it called tools, run them. Otherwise go to critic."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "critic"


def should_revise(state: AgentState) -> str:
    """After critic node: if approved or max retries hit, finish. Else loop back."""
    if state.get("final_answer"):
        return "end"
    if state.get("critic_retries", 0) >= CRITIC_MAX_RETRIES:
        return "end"
    return "revise"


def finalize_node(state: AgentState) -> dict:
    """Ensure final_answer is set even if critic loop was force-ended."""
    if not state.get("final_answer"):
        return {"final_answer": state["messages"][-1].content}
    return {"final_answer": state["final_answer"]}


# ── Build the graph ──────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("critic", critic_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue_to_tools,
        {"tools": "tools", "critic": "critic"},
    )
    graph.add_edge("tools", "agent")

    graph.add_conditional_edges(
        "critic",
        should_revise,
        {"revise": "agent", "end": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()


# Compiled graph, ready to invoke
research_agent = build_graph()


def run_agent(question: str, session_id: str) -> dict:
    """
    Run the agent on a question.
    Returns: {"answer": str, "critic_retries": int, "message_count": int}
    """
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "critic_feedback": None,
        "critic_retries": 0,
        "final_answer": None,
    }

    result = research_agent.invoke(initial_state, config={"recursion_limit": MAX_ITERATIONS * 4})

    return {
        "answer": result["final_answer"],
        "critic_retries": result.get("critic_retries", 0),
        "message_count": len(result["messages"]),
    }
