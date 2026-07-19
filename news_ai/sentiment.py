"""News ingestion with source-level deduplication and lexicon sentiment suitable for financial headlines."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from abc import ABC, abstractmethod
import hashlib
import re
import httpx

POSITIVE = {
    "beat",
    "growth",
    "profit",
    "approval",
    "upgrade",
    "dividend",
    "buyback",
    "order",
    "contract",
    "record",
    "surge",
    "rally",
}
NEGATIVE = {
    "fraud",
    "probe",
    "penalty",
    "loss",
    "downgrade",
    "default",
    "resign",
    "ban",
    "recall",
    "weak",
    "fall",
    "decline",
}


@dataclass(frozen=True)
class NewsItem:
    title: str
    source: str
    published_at: datetime
    url: str
    description: str = ""


@dataclass(frozen=True)
class Sentiment:
    score: float
    confidence: float
    explanation: str
    items: tuple[NewsItem, ...] = ()


class NewsProvider(ABC):
    @abstractmethod
    def fetch(self, query: str, since: datetime) -> list[NewsItem]:
        """Return normalized articles published after ``since``."""


class GdeltNewsProvider(NewsProvider):
    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"

    def fetch(self, query: str, since: datetime) -> list[NewsItem]:
        params = {
            "query": query,
            "mode": "artlist",
            "format": "json",
            "maxrecords": 50,
            "startdatetime": since.strftime("%Y%m%d%H%M%S"),
        }
        response = httpx.get(self.endpoint, params=params, timeout=10)
        response.raise_for_status()
        articles = response.json().get("articles", [])
        return [
            NewsItem(
                title=a.get("title", ""),
                source=a.get("domain", "gdelt"),
                published_at=datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(
                    tzinfo=UTC
                ),
                url=a.get("url", ""),
            )
            for a in articles
            if a.get("title")
        ]


class NewsApiProvider(NewsProvider):
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("NEWS_API_KEY is required when NEWS_PROVIDER=newsapi")
        self.api_key = api_key

    def fetch(self, query: str, since: datetime) -> list[NewsItem]:
        response = httpx.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "from": since.isoformat(),
                "language": "en",
                "sortBy": "publishedAt",
                "apiKey": self.api_key,
            },
            timeout=10,
        )
        response.raise_for_status()
        return [
            NewsItem(
                title=a["title"],
                source=a["source"]["name"],
                published_at=datetime.fromisoformat(
                    a["publishedAt"].replace("Z", "+00:00")
                ),
                url=a["url"],
                description=a.get("description") or "",
            )
            for a in response.json().get("articles", [])
        ]


class NewsAnalyzer:
    def __init__(self, provider: NewsProvider | None = None):
        if provider is not None:
            self.provider = provider
        else:
            from core.config import get_settings

            settings = get_settings()
            api_key = (settings.news_api_key or "").strip()
            if settings.news_provider == "newsapi" and api_key and api_key.lower() not in {
                "your_key_here",
                "changeme",
                "placeholder",
                "dummy",
                "test",
            }:
                self.provider = NewsApiProvider(api_key)
            else:
                self.provider = GdeltNewsProvider()

    def analyze(self, symbol: str, hours: int = 24) -> Sentiment:
        if "STOCK" in symbol or not symbol:
            return Sentiment(0, 0, "News bypassed for synthetic symbol")
        try:
            from core.config import get_settings
            settings = get_settings()
            if settings.news_provider == "none" or not settings.news_provider:
                return Sentiment(0, 0, "News bypassed by configuration")
        except Exception:
            pass

        try:
            items = self.provider.fetch(
                symbol, datetime.now(UTC) - timedelta(hours=hours)
            )
        except (httpx.HTTPError, ValueError) as exc:
            return Sentiment(0, 0, f"News unavailable: {exc.__class__.__name__}")
        unique = []
        seen = set()
        for item in items:
            fingerprint = hashlib.sha256(
                re.sub(r"\W+", "", item.title.lower()).encode()
            ).hexdigest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                unique.append(item)
        if not unique:
            return Sentiment(0, 0, "No material news in lookback window")
        scores = []
        for item in unique:
            terms = set(
                re.findall(r"[a-z]+", f"{item.title} {item.description}".lower())
            )
            scores.append(
                (len(terms & POSITIVE) - len(terms & NEGATIVE))
                / max(1, len(terms & POSITIVE) + len(terms & NEGATIVE))
            )
        score = sum(scores) / len(scores)
        confidence = min(0.9, 0.3 + 0.1 * len(unique) + 0.3 * abs(score))
        return Sentiment(
            score,
            confidence,
            f"{len(unique)} deduplicated news items; headline polarity {score:+.2f}",
            tuple(unique),
        )
