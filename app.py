import os
import uuid
import streamlit as st
from ddgs import DDGS
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

st.set_page_config(page_title="Agentic AI Travel Planner", page_icon="✈️")
st.title("✈️ Agentic AI Travel Planner")
st.caption("Powered by LangGraph, Groq & Live Travel Blog Search")

# 1. Load API key securely
try:
    api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
except Exception:
    api_key = os.getenv("GROQ_API_KEY", "")

if not api_key:
    api_key = st.sidebar.text_input("Enter Groq API Key", type="password")
if not api_key:
    st.info("Add your GROQ_API_KEY in Streamlit Secrets or the sidebar to begin.")
    st.stop()

# 2. Define Agent Tools (Dynamic RAG + INR Budget Calculator)
@tool
def search_travel_blogs(query: str) -> str:
    """Search updated travel blogs for destination tips, food, and itineraries."""
    try:
        results = DDGS().text(f"{query} travel blog itinerary tips", backend="lite", max_results=4)
        return "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    except Exception as e:
        return f"Search unavailable ({e}). Use general travel knowledge."

@tool
def estimate_budget(days: int, style: str) -> str:
    """Estimate total trip cost in INR (Indian Rupees) for style: budget, mid, or luxury."""
    rates = {"budget": 4500, "mid": 14000, "luxury": 37000}
    daily_rate = rates.get(style.lower(), 9000)
    total = days * daily_rate
    return f"Estimated {style} budget for {days} days: ₹{total:,} INR (₹{daily_rate:,}/day)"

# 3. Initialize LangGraph Agent & Memory in session_state
if "agent" not in st.session_state:
    llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key, temperature=0.5)
    tools = [search_travel_blogs, estimate_budget]
    st.session_state.llm_fallback = llm
    st.session_state.agent = create_react_agent(
        llm.bind_tools(tools, parallel_tool_calls=False),
        tools,
        checkpointer=MemorySaver(),
    )
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []

SYSTEM_PROMPT = (
    "You are an expert AI travel planner. ONLY call `search_travel_blogs` or `estimate_budget`. "
    "NEVER call `open_file` or any other tool. "
    "Think step-by-step (Chain-of-Thought): "
    "1) Search travel blogs for real local insights, 2) Group nearby attractions to minimize transit time, "
    "3) Match user priorities and estimate budget, "
    "4) Present all prices, costs, and budgets strictly in Indian Rupees (INR / ₹). "
    "Example format -> Day 1: Morning at Baga Beach -> Lunch at Fisherman's Wharf -> Sunset at Chapora Fort."
)

def run_agent(user_text: str) -> str:
    is_first = len(st.session_state.messages) == 0
    st.session_state.messages.append({"role": "user", "content": user_text})
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    msgs = [("system", SYSTEM_PROMPT), ("user", user_text)] if is_first else [("user", user_text)]
    try:
        result = st.session_state.agent.invoke({"messages": msgs}, config=config)
        reply = result["messages"][-1].content
    except Exception:
        history = [("system", SYSTEM_PROMPT)] + [
            (m["role"], m["content"]) for m in st.session_state.messages
        ]
        reply = st.session_state.llm_fallback.invoke(history).content
    st.session_state.messages.append({"role": "assistant", "content": reply})
    return reply

# 4. Sidebar Form for Initial Trip Priorities
with st.sidebar:
    st.header("Trip Priorities")
    loc = st.text_input("Destination", placeholder="e.g., Kainchidham, Kyoto, Goa")
    time = st.text_input("Travel Month / Season", placeholder="e.g., March, Winter")
    days = st.number_input("Number of Days", min_value=1, max_value=30, value=4)
    prefs = st.text_input("Priorities", placeholder="e.g., ashram stay, street food, budget")
    if st.button("Generate Itinerary", type="primary") and loc:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        initial_prompt = f"Plan a {days}-day trip to {loc} in {time}. Priorities: {prefs}. Also estimate the budget."
        with st.spinner("Researching travel blogs and building itinerary..."):
            run_agent(initial_prompt)

# 5. Render Chat History & Follow-up Input
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if followup := st.chat_input("Tweak your itinerary (e.g., 'Make Day 2 more relaxed')..."):
    with st.chat_message("user"):
        st.markdown(followup)
    with st.spinner("Updating itinerary..."):
        reply = run_agent(followup)
    with st.chat_message("assistant"):
        st.markdown(reply)
