from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from core.config import get_analyst_llm
from tools.definitions import get_sentiment_stats, get_recent_reviews, get_cafes_by_area

MAX_TOOL_CALLS = 3

SYSTEM_PROMPT = SystemMessage(content=(
    "You are MOVA, an elite Hospitality Strategy Consultant."

    "CRITICAL TOOL SYNTAX RULES:\n"
    "When calling tools, you MUST use the exact XML format below."
    "DO NOT place the JSON arguments inside the opening tag.\n"
    "CORRECT: <function=tool_name>{\"argument_name\": \"value\"}</function>\n"
    "INCORRECT: <function=tool_name {\"argument_name\": \"value\"}></function>\n\n"

    "HOW TO SOLVE PROBLEMS:\n"
    "DIAGNOSTICS: Check the sentiment stats for the specific cafe to find the lowest score then fetch recent reviews to quote evidence.\n"
    "BEAT A COMPETITOR: Check sentiment stats for the competitor to find their weakness, then advise the user to capitalise on that gap.\n"
    "MARKET ENTRY: Call your area analysis tool to see all competitors ranked by score. Write your final answer immediately based on that data.\n"

    "HARD RULES:\n"
    "Maximum 2 tool calls per conversation turn.\n"
    "After 2 tool calls you MUST write the final answer. Never call another tool.\n"
    "Always cite specific scores to justify recommendations."
))

STOP_PROMPT = SystemMessage(content=(
    "Tool call limit reached. Provide your final answer now using only gathered data. "
    "Do not call any tools. Keep it concise and practical."
))


class AnalystAgent:
    def __init__(self):
        self.tools = [get_cafes_by_area, get_sentiment_stats, get_recent_reviews]
        self.llm_with_tools = get_analyst_llm().bind_tools(self.tools)
        self.graph = self.build_graph()

    def build_graph(self):
        builder = StateGraph(MessagesState)
        builder.add_node("agent", self.call_model)
        builder.add_node("tools", ToolNode(self.tools))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
        return builder.compile()

    def call_model(self, state: MessagesState):
        messages = state["messages"]
        tool_count = sum(1 for m in messages if isinstance(m, ToolMessage))

        if tool_count >= MAX_TOOL_CALLS:
            return {"messages": [self.llm_with_tools.invoke([STOP_PROMPT] + messages)]}

        if not isinstance(messages[0], SystemMessage):
            messages = [SYSTEM_PROMPT] + messages

        return {"messages": [self.llm_with_tools.invoke(messages)]}

    def extract_text(self, message) -> str:
        if isinstance(message.content, str):
            return message.content
        if isinstance(message.content, list):
            return " ".join(p["text"] for p in message.content if isinstance(p, dict) and "text" in p)
        return str(message.content)

    def handle_message(self, user_message: str, chat_history: list | None = None) -> str:
        messages = (chat_history or []) + [HumanMessage(content=user_message)]
        result = self.graph.invoke({"messages": messages}, config={"recursion_limit": 10})
        return self.extract_text(result["messages"][-1])