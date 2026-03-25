import sys
import time
import json
from dotenv import load_dotenv
from agents.orchestrator import Orchestrator

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

load_dotenv()

class MetricsTracker:
    def __init__(self):
        self.turns: list[dict] = []

    def record(self, route: str, latency_s: float, response_len: int):
        self.turns.append({
            "route": route,
            "latency_s": round(latency_s, 2),
            "response_len": response_len,
        })

    def summary(self) -> str:
        if not self.turns:
            return "No turns recorded."
        n = len(self.turns)
        analysis_turns = sum(1 for t in self.turns if t["route"] == "analysis")
        chat_turns = n - analysis_turns
        avg_latency = sum(t["latency_s"] for t in self.turns) / n
        avg_len = sum(t["response_len"] for t in self.turns) / n
        lines = [
            f"\n{Colors.HEADER}{Colors.BOLD}-- Session Metrics --{Colors.ENDC}",
            f"  Total turns       : {n}",
            f"  Analysis turns    : {analysis_turns}  ({analysis_turns/n*100:.0f}%)",
            f"  Chat turns        : {chat_turns}  ({chat_turns/n*100:.0f}%)",
            f"  Avg latency       : {avg_latency:.2f}s",
            f"  Avg response len  : {avg_len:.0f} chars",
        ]
        for i, t in enumerate(self.turns, 1):
            lines.append(
                f"  Turn {i:>2}: [{t['route']:8}] {t['latency_s']:.2f}s  {t['response_len']} chars"
            )
        return "\n".join(lines)


def vader_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def star_label(rating: int) -> str:
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


def compute_sentiment_accuracy() -> str:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()

        with open("data/reviews.json", encoding="utf-8") as f:
            data = json.load(f)

        labelled = [
            r for r in data
            if r.get("Review", "").strip() and r.get("Rating") is not None
        ]

        if not labelled:
            return f"{Colors.FAIL}No labelled reviews found.{Colors.ENDC}"

        correct = 0
        per_class: dict[str, dict[str, int]] = {
            "positive": {"tp": 0, "fp": 0, "fn": 0},
            "negative": {"tp": 0, "fp": 0, "fn": 0},
            "neutral":  {"tp": 0, "fp": 0, "fn": 0},
        }

        for r in labelled:
            compound = analyzer.polarity_scores(r["Review"])["compound"]
            pred = vader_label(compound)
            truth = star_label(int(r["Rating"]))

            if pred == truth:
                correct += 1
                per_class[truth]["tp"] += 1
            else:
                per_class[truth]["fn"] += 1
                per_class[pred]["fp"] += 1

        n = len(labelled)
        accuracy = correct / n * 100

        lines = [
            f"\n{Colors.HEADER}{Colors.BOLD}-- Sentiment Engine Benchmark --{Colors.ENDC}",
            f"  Reviews evaluated : {n}",
            f"  Overall accuracy  : {Colors.BOLD}{accuracy:.1f}%{Colors.ENDC}",
        ]

        for cls, counts in per_class.items():
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall    = tp / (tp + fn) if (tp + fn) else 0.0
            f1        = (2 * precision * recall / (precision + recall)
                         if (precision + recall) else 0.0)
            lines.append(
                f"  {cls:8}: precision={precision:.2f}  recall={recall:.2f}  F1={f1:.2f}"
            )

        return "\n".join(lines)

    except Exception as e:
        return f"{Colors.FAIL}Benchmark error: {e}{Colors.ENDC}"

def type_effect(text):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(0.01)
    print()

def main():
    try:
        orchestrator = Orchestrator()
        session_id = "terminal_user_1"
        metrics = MetricsTracker()

        print(compute_sentiment_accuracy())
        print("-" * 50)

        while True:
            user_input = input(f"{Colors.BLUE}{Colors.BOLD}You: {Colors.ENDC}")
            
            if user_input.lower() in ['exit', 'quit', 'q']:
                print(f"\n{Colors.HEADER}Goodbye! Closing session.{Colors.ENDC}")
                print(metrics.summary())
                break
            
            if not user_input.strip():
                continue

            print(f"{Colors.WARNING} > Agent is thinking...{Colors.ENDC}", end="\r")
            
            try:
                t0 = time.perf_counter()
                response = orchestrator.handle_chat(user_input, session_id=session_id)
                latency = time.perf_counter() - t0

                route = "analysis" if orchestrator._route(user_input) == "analysis" else "chat"
                metrics.record(route, latency, len(response))

                sys.stdout.write("\033[K") 
                
                print(f"{Colors.GREEN}{Colors.BOLD}MOVA Agent:{Colors.ENDC} ", end="")
                type_effect(response)
                print(f"{Colors.WARNING}  [{route} | {latency:.2f}s | {len(response)} chars]{Colors.ENDC}")
                print("-" * 50)
                
            except Exception as e:
                print(f"\n{Colors.FAIL}Error: {e}{Colors.ENDC}")

    except Exception as e:
        print(f"{Colors.FAIL}Critical Start Error: {e}{Colors.ENDC}")
        print("Check your .env file and API keys.")

if __name__ == "__main__":
    main()