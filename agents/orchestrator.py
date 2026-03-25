from agents.analyst import AnalystAgent
from core.config import get_orchestrator_llm
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

ROUTER_PROMPT = SystemMessage(content=(
    "You are a routing assistant. Classify the user message into exactly one of two categories:\n"
    "Use 'analysis' when the user is asking about cafes, competitors, business advice, market research, "
    "opening a venue, food/service quality or any hospitality strategy topic.\n"
    "Use 'chat' when greetings, thanks, small talk or anything unrelated to cafe/business analysis.\n\n"
    "Reply with ONLY the single word: analysis OR chat. No punctuation, no explanation."
))

CHAT_PROMPT = SystemMessage(content=(
    "You are MOVA, a friendly Hospitality Strategy Consultant assistant."
    "Answer conversationally and briefly."
    "If the user seems to be leading toward a business question, invite them to ask it."
))

class Orchestrator:
    def __init__(self):
        self.agent = AnalystAgent()
        self.router_llm = get_orchestrator_llm()
        self.memory_store = {}

    def route(self, user_message: str) -> str:
        try:
            result = self.router_llm.invoke([ROUTER_PROMPT, HumanMessage(content=user_message)])
            label = result.content.strip().lower()
            return "analysis" if "analysis" in label else "chat"
        except Exception:
            return "chat"

    def process_chat(self, user_message: str, history: list) -> str:
        messages = [CHAT_PROMPT] + history + [HumanMessage(content=user_message)]
        return self.router_llm.invoke(messages).content

    def handle_chat(self, user_message: str, session_id: str = "default") -> str:
        history = self.memory_store.get(session_id, [])

        if self.route(user_message) == "chat":
            response = self.process_chat(user_message, history)
        else:
            response = self.agent.handle_message(user_message, history)

        self.memory_store[session_id] = (
            history + [HumanMessage(content=user_message), AIMessage(content=response)]
        )[-10:]

        return response