import json
import os
from typing import Optional
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
from tools.sentiment_analysis import AspectSentimentEngine 

load_dotenv()

mcp = FastMCP("MovaAgent")

DATA_PATH = os.path.join("data", "reviews.json")


def load_reviews() -> list:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"File not found at {DATA_PATH}")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@mcp.resource("reviews://all")
def get_reviews_resource() -> str:
    try:
        data = load_reviews()
        return json.dumps(data, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

@mcp.tool()
def analyze_aspect_sentiment(reviews_text_list: list[str]) -> str:
    try:
        engine = AspectSentimentEngine()
        results = engine.analyze(reviews_text_list)
        return json.dumps(results, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def get_sentiment_stats(target_cafe: Optional[str] = None) -> str:
    try:
        raw_data = load_reviews()
        
        if target_cafe:
            raw_data = [r for r in raw_data if r.get("Cafe", "").lower() == target_cafe.lower()]
            if not raw_data:
                return f"Error: No reviews found for '{target_cafe}'."
                
        texts = [r["Review"] for r in raw_data if r.get("Review")]
        return json.dumps(AspectSentimentEngine().analyze(texts), indent=2)
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def get_recent_reviews(limit: int = 3) -> str:
    try:
        data = load_reviews()
        return json.dumps(data[:limit], indent=2)
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def get_cafes_by_area(area: str = "Soho") -> str:
    try:
        raw_data = load_reviews()
        area_reviews = [r for r in raw_data if r.get("Area", "").lower() == area.lower()]
        
        if not area_reviews:
            return f"No data found for area '{area}'."

        cafe_texts: dict[str, list[str]] = {}
        for r in area_reviews:
            if review := r.get("Review"):
                cafe_texts.setdefault(r.get("Cafe", "Unknown"), []).append(review)

        engine = AspectSentimentEngine()
        results = []
        for cafe, texts in cafe_texts.items():
            s = engine.analyze(texts)
            results.append({
                "cafe": cafe,
                "overall_score": s.get("overall_score", 0),
                "review_count": s.get("total_reviews", 0),
                "food_score": s.get("aspects", {}).get("food", {}).get("normalized_score", 0),
                "service_score": s.get("aspects", {}).get("service", {}).get("normalized_score", 0),
                "atmosphere_score": s.get("aspects", {}).get("atmosphere", {}).get("normalized_score", 0),
                "price_score": s.get("aspects", {}).get("price", {}).get("normalized_score", 0),
            })
            
        results.sort(key=lambda x: x["overall_score"])
        
        if results:
            avg_market_score = sum(r["overall_score"] for r in results) / len(results)
        else:
            avg_market_score = 0
            
        final_output = {
            "area": area,
            "average_market_score": round(avg_market_score, 2),
            "cafes": results
        }
        
        return json.dumps(final_output, indent=2)
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    mcp.run()