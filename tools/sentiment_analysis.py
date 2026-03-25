import re
import nltk
from typing import List, Dict
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

for resource in [
    "punkt",
    "stopwords",
    "wordnet",
    "omw-1.4"
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource, quiet=True)


class AspectSentimentEngine:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.stopwords = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

        self.aspects_map = {
            "food": {
                "food", "taste", "dish", "meal", "menu",
                "coffee", "latte", "drink", "flavor",
                "delicious", "cold", "hot"
            },
            "service": {
                "service", "staff", "waiter", "waitress",
                "manager", "rude", "friendly", "slow",
                "fast", "ignored", "polite"
            },
            "price": {
                "price", "expensive", "cheap", "value",
                "bill", "cost", "money", "overpriced"
            },
            "atmosphere": {
                "atmosphere", "music", "noise", "loud",
                "quiet", "decor", "clean", "dirty",
                "cozy", "vibe", "place"
            }
        }

    def preprocess_sentence(self, sentence: str) -> List[str]:
        sentence = re.sub(r"[^a-z\s]", " ", sentence.lower())
        tokens = word_tokenize(sentence)
        tokens = [t for t in tokens if t not in self.stopwords and len(t) > 2]
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def detect_aspects(self, tokens: List[str]) -> List[str]:
        token_set = set(tokens)
        detected = [aspect for aspect, kw in self.aspects_map.items() if token_set & kw]
        return detected or ["general"]

    def analyze(self, reviews: List[str]) -> Dict:
        results = {
            "overall_score": 0.0,
            "total_reviews": len(reviews),
            "aspects": {
                "food": {"score_sum": 0.0, "count": 0, "positive_sentences": [], "negative_sentences": []},
                "service": {"score_sum": 0.0, "count": 0, "positive_sentences": [], "negative_sentences": []},
                "price": {"score_sum": 0.0, "count": 0, "positive_sentences": [], "negative_sentences": []},
                "atmosphere": {"score_sum": 0.0, "count": 0, "positive_sentences": [], "negative_sentences": []},
                "general": {"score_sum": 0.0, "count": 0}
            }
        }

        if not reviews:
            return results

        total_compound_sum = 0.0

        for review in reviews:
            review_score = self.analyzer.polarity_scores(review)["compound"]
            total_compound_sum += review_score

            sentences = sent_tokenize(review)

            for sentence in sentences:
                sentiment = self.analyzer.polarity_scores(sentence)["compound"]

                if -0.05 < sentiment < 0.05:
                    continue

                tokens = self.preprocess_sentence(sentence)
                aspects = self.detect_aspects(tokens)

                for aspect in aspects:
                    results["aspects"][aspect]["score_sum"] += sentiment
                    results["aspects"][aspect]["count"] += 1

                    if aspect != "general":
                        if sentiment > 0:
                            target = results["aspects"][aspect]["positive_sentences"]
                        else:
                            target = results["aspects"][aspect]["negative_sentences"]

                        if len(target) < 5:
                            target.append(sentence)

        results["overall_score"] = round(
            (total_compound_sum / len(reviews) + 1) * 5,
            2
        )

        for aspect, data in results["aspects"].items():
            if data["count"] > 0:
                avg = data["score_sum"] / data["count"]
                data["normalized_score"] = round((avg + 1) * 5, 1)
            else:
                data["normalized_score"] = None

            del data["score_sum"]

        return results
