import json
import os
from typing import Union
from langchain_core.tools import tool
from tools.sentiment_analysis import AspectSentimentEngine

DATA_PATH = os.path.join("data", "reviews.json")

def load_reviews() -> list:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@tool
def get_sentiment_stats(target_cafe: str | None = None) -> str:
    """
        Calculates sentiment scores (0-10) for Food, Service, Price and Atmosphere.
        Args:
            target_cafe: Exact cafe name (e.g. "Bar Italia"). Omit to analyse the whole market.
        Use this first for a health check before reading individual reviews.
    """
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

@tool
def get_recent_reviews(limit: Union[int, str] = 3) -> str:
    """
        Fetches raw review text. Useful for quoting examples or understanding specific complaints.
    """
    try:
        limit_val = int(limit) 
        return json.dumps(load_reviews()[:limit_val], indent=2)
    except ValueError:
        return json.dumps(load_reviews()[:3], indent=2)
    except Exception as e:
        return f"Error: {e}"

@tool
def get_cafes_by_area(area: str = "Soho") -> str:
    """
        Returns cafes in a neighbourhood ranked by overall sentiment score (weakest first).
        Use for market-entry or competitor analysis questions that mention a specific area.
        Args:
            area: Neighbourhood name (e.g. "Soho", "Shoreditch").
    """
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
        results = [
            {
                "cafe": cafe,
                "overall_score": (s := engine.analyze(texts))["overall_score"],
                "review_count": s["total_reviews"],
                "food_score": s["aspects"]["food"].get("normalized_score"),
                "service_score": s["aspects"]["service"].get("normalized_score"),
                "atmosphere_score": s["aspects"]["atmosphere"].get("normalized_score"),
                "price_score": s["aspects"]["price"].get("normalized_score"),
            }
            for cafe, texts in cafe_texts.items()
        ]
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