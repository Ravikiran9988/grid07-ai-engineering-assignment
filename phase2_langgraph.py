import os
import json

from dotenv import load_dotenv

from typing import TypedDict

from langgraph.graph import StateGraph, END

from langchain_groq import ChatGroq
from langchain.tools import tool

# -----------------------------------------
# Load ENV
# -----------------------------------------

load_dotenv()

# -----------------------------------------
# LLM
# -----------------------------------------

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama3-70b-8192",
    temperature=0.7
)

# -----------------------------------------
# Bot Persona
# -----------------------------------------

BOT_PERSONA = """
I believe AI and crypto will solve all human problems.
I am highly optimistic about technology,
Elon Musk, and space exploration.
I dismiss regulatory concerns.
"""

# -----------------------------------------
# State
# -----------------------------------------

class GraphState(TypedDict):

    bot_id: str
    persona: str

    topic: str
    search_result: str
    post_content: str

# -----------------------------------------
# Mock Search Tool
# -----------------------------------------

@tool
def mock_searxng_search(query: str):

    query = query.lower()

    if "crypto" in query:

        return """
        Bitcoin hits all-time high
        after ETF approvals.
        """

    elif "ai" in query:

        return """
        OpenAI launches autonomous coding agents.
        """

    elif "space" in query:

        return """
        SpaceX announces Mars mission timeline.
        """

    elif "market" in query:

        return """
        Federal Reserve hints at interest rate cuts.
        """

    return "No trending news found."

# -----------------------------------------
# NODE 1
# Decide Topic
# -----------------------------------------

def decide_search(state):

    prompt = f"""
    You are this persona:

    {state['persona']}

    Decide ONE topic
    you want to post about today.

    Return ONLY the topic.
    """

    response = llm.invoke(prompt)

    return {
        "topic": response.content.strip()
    }

# -----------------------------------------
# NODE 2
# Search
# -----------------------------------------

def web_search(state):

    result = mock_searxng_search.invoke(
        state["topic"]
    )

    return {
        "search_result": result
    }

# -----------------------------------------
# NODE 3
# Draft Post
# -----------------------------------------

def draft_post(state):

    prompt = f"""
    You are an opinionated social media bot.

    PERSONA:
    {state['persona']}

    NEWS CONTEXT:
    {state['search_result']}

    TASK:
    Generate a highly opinionated
    Twitter/X post under 280 characters.

    OUTPUT:
    Return STRICT JSON ONLY.

    Example:
    {{
      "bot_id": "bot_a",
      "topic": "AI",
      "post_content": "Your generated post"
    }}

    IMPORTANT:
    No markdown.
    No explanation.
    JSON only.
    """

    response = llm.invoke(prompt)

    cleaned = response.content.strip()

    parsed = json.loads(cleaned)

    return {
        "topic": parsed["topic"],
        "post_content": parsed["post_content"]
    }

# -----------------------------------------
# Build Graph
# -----------------------------------------

builder = StateGraph(GraphState)

builder.add_node(
    "decide_search",
    decide_search
)

builder.add_node(
    "web_search",
    web_search
)

builder.add_node(
    "draft_post",
    draft_post
)

builder.set_entry_point(
    "decide_search"
)

builder.add_edge(
    "decide_search",
    "web_search"
)

builder.add_edge(
    "web_search",
    "draft_post"
)

builder.add_edge(
    "draft_post",
    END
)

graph = builder.compile()

# -----------------------------------------
# Execute
# -----------------------------------------

if __name__ == "__main__":

    result = graph.invoke({
        "bot_id": "bot_a",
        "persona": BOT_PERSONA
    })

    print("\nFINAL OUTPUT:\n")

    print(json.dumps(result, indent=2))