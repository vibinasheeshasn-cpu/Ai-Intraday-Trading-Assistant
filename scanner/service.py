from concurrent.futures import ThreadPoolExecutor
from core.config import get_settings
from core.decision import decide
from core.models import Action, ScanResponse
from indicators.technical import features
from market.providers import get_provider
from news_ai.sentiment import NewsAnalyzer
from patterns.structure import detect


class Scanner:
    def __init__(self, provider=None, settings=None):
        self.settings = settings or get_settings()
        self.provider = provider or get_provider(
            self.settings.data_provider,
            access_token=self.settings.upstox_access_token,
            base_url=str(self.settings.upstox_base_url),
            universe_symbols=self.settings.universe_symbols,
        )
        self.news = NewsAnalyzer()

    def _scan(self, symbol, context):
        try:
            candles = self.provider.candles(symbol, "5m", limit=200)
            if len(candles) < 10:
                return None
            df = features(candles)
            quote = self.provider.quote(symbol)
            return decide(
                symbol,
                df,
                detect(df),
                context,
                self.news.analyze(symbol),
                self.settings,
                quote=quote,
            )
        except Exception:
            return None

    def scan(self, limit=None):
        context = self.provider.context()
        symbols = self.provider.universe(limit or self.settings.universe_size)
        with ThreadPoolExecutor(max_workers=self.settings.scan_workers) as pool:
            picks = list(pool.map(lambda s: self._scan(s, context), symbols))
        picks = sorted(
            (p for p in picks if p is not None and p.action != Action.WAIT),
            key=lambda p: p.score,
            reverse=True,
        )[:5]
        return ScanResponse(
            recommendations=picks,
            message=None if picks else "No High Confidence Trade Today",
        )
