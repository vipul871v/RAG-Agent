
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver


# --------------------------------
# 1. Load environment variables
# --------------------------------

load_dotenv()

required_vars = [
    "GOOGLE_API_KEY",
    "LANGSMITH_API_KEY",
]

missing = [key for key in required_vars if not os.getenv(key)]

if missing:
    raise ValueError(f"Missing environment variables: {missing}")


# --------------------------------
# 2. Define tools
# --------------------------------

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


tools = [add, multiply]


# --------------------------------
# 3. Initialize Gemini
# --------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


# --------------------------------
# 4. Define assistant node
# --------------------------------

def assistant(state: MessagesState):

    system_message = SystemMessage(
        content="""
        You are a helpful AI assistant.

        Answer questions clearly and concisely.

        For mathematical addition and multiplication,
        use the appropriate calculator tool.

        Explain the result to the user.
        """
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}


# --------------------------------
# 5. Build LangGraph
# --------------------------------

builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")

builder.add_conditional_edges(
    "assistant",
    tools_condition
)

builder.add_edge("tools", "assistant")


# --------------------------------
# 6. Add conversation memory
# --------------------------------

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# --------------------------------
# 7. Chat loop
# --------------------------------

THREAD_ID = "demo-thread-1"

config = {
    "configurable": {
        "thread_id": THREAD_ID
    },
    "tags": ["local-demo"],
    "metadata": {
        "environment": "development"
    }
}


print("\nLangGraph + Gemini + LangSmith Agent")
print("Type 'exit' to stop.\n")

while True:

    user_input = input("You: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    if not user_input:
        continue

    result = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_input
                }
            ]
        },
        config=config
    )

    print("\nAssistant:", result["messages"][-1].content)
    print()
