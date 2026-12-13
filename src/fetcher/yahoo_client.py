"""Yahoo Finance 日足OHLCV取得・タイムゾーン正規化・ローカルキャッシュモジュール."""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
}


def _safe_cache_name(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", symbol)


class YahooFinanceClient:
    """純粋標準ライブラリ(urllib)による安定・高速 Yahoo Chart API クライアント."""

    HOSTS = (
        "https://query1.finance.yahoo.com",
        "https://query2.finance.yahoo.com",
    )

    def __init__(
        self,
        cache_dir: str | Path,
        range_str: str = "2y",
        timeout: int = 10,
        max_retries: int = 3,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.range_str = range_str
        self.timeout = timeout
        self.max_retries = max_retries

    def _cache_path(self, symbol: str, cache_date: str) -> Path:
        return self.cache_dir / f"{_safe_cache_name(symbol)}_{cache_date}_{self.range_str}.json"

    def _find_recent_cache(self, symbol: str, max_age_hours: float = 48.0) -> Path | None:
        now_jst = datetime.now(ZoneInfo("Asia/Tokyo"))
        today_c = self._cache_path(symbol, now_jst.strftime("%Y-%m-%d"))
        if today_c.exists():
            return today_c
        # 土日（市場休場）は直近48時間以内の取得済みキャッシュを再利用
        candidates = sorted(
            self.cache_dir.glob(f"{_safe_cache_name(symbol)}_*_{self.range_str}.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            return None
        latest = candidates[0]
        age_hours = (time.time() - latest.stat().st_mtime) / 3600.0
        if now_jst.weekday() >= 5 and age_hours <= max_age_hours:
            return latest
        return None

    def _fetch_raw_json(self, symbol: str, use_cache: bool = True) -> dict[str, Any]:
        now_jst = datetime.now(ZoneInfo("Asia/Tokyo"))
        today_jst = now_jst.strftime("%Y-%m-%d")
        cpath = self._cache_path(symbol, today_jst)
        if use_cache:
            hit = self._find_recent_cache(symbol)
            if hit is not None:
                try:
                    return json.loads(hit.read_text(encoding="utf-8"))
                except Exception:
                    pass

        encoded_sym = urllib.parse.quote(symbol, safe="")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            host = self.HOSTS[attempt % len(self.HOSTS)]
            url = (
                f"{host}/v8/finance/chart/{encoded_sym}"
                f"?interval=1d&range={self.range_str}&events=splits"
            )
            req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                payload = json.loads(raw)
                result = payload.get("chart", {}).get("result")
                if not result:
                    err_info = payload.get("chart", {}).get("error")
                    raise ValueError(f"Empty chart result for {symbol}: {err_info}")
                cpath.write_text(raw, encoding="utf-8")
                return payload
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep((0.7 * (2**attempt)) + random.uniform(0.1, 0.4))
                    continue
                raise
            except Exception as e:
                last_err = e
                time.sleep(0.4 * (attempt + 1))

        # 通信失敗時もキャッシュがあればフォールバック利用
        fallback_candidates = sorted(
            self.cache_dir.glob(f"{_safe_cache_name(symbol)}_*_{self.range_str}.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if fallback_candidates:
            try:
                return json.loads(fallback_candidates[0].read_text(encoding="utf-8"))
            except Exception:
                pass

        raise RuntimeError(f"Failed to fetch {symbol} after {self.max_retries} retries: {last_err}")

    @staticmethod
    def parse_chart_payload(payload: dict[str, Any], symbol: str) -> pd.DataFrame:
        """Yahoo Chart API JSONを分割調整済み・配当非調整のOHLCV DataFrameに変換する."""
        result = payload["chart"]["result"][0]
        meta = result.get("meta", {})
        tz_name = meta.get("exchangeTimezoneName") or (
            "Asia/Tokyo" if symbol.endswith(".T") else "America/New_York"
        )
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            tz = ZoneInfo("Asia/Tokyo")

        timestamps = result.get("timestamp") or []
        quote_list = result.get("indicators", {}).get("quote") or []
        if not timestamps or not quote_list:
            return pd.DataFrame(
                columns=["date", "open", "high", "low", "close", "volume", "turnover"]
            )

        q = quote_list[0]
        opens = q.get("open") or []
        highs = q.get("high") or []
        lows = q.get("low") or []
        closes = q.get("close") or []
        volumes = q.get("volume") or []

        rows_by_date: dict[str, dict[str, float]] = {}
        for i, ts in enumerate(timestamps):
            if i >= len(opens) or i >= len(highs) or i >= len(lows) or i >= len(closes):
                continue
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            v = volumes[i] if i < len(volumes) else 0.0
            if o is None or h is None or l is None or c is None:
                continue
            if o <= 0 or h <= 0 or l <= 0 or c <= 0:
                continue
            vol = float(v) if v is not None and v >= 0 else 0.0
            dt_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
            # 同一日重複(場中最新足など)は後続のレコードで上書き
            rows_by_date[dt_str] = {
                "date": dt_str,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": vol,
                "turnover": float(c) * vol,
            }

        if not rows_by_date:
            return pd.DataFrame(
                columns=["date", "open", "high", "low", "close", "volume", "turnover"]
            )

        df = pd.DataFrame(sorted(rows_by_date.values(), key=lambda x: x["date"]))
        return df.reset_index(drop=True)

    def fetch_symbol(self, symbol: str, use_cache: bool = True) -> pd.DataFrame:
        payload = self._fetch_raw_json(symbol, use_cache=use_cache)
        return self.parse_chart_payload(payload, symbol)

    def fetch_many(
        self,
        symbols: list[str],
        max_workers: int = 5,
        use_cache: bool = True,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """複数銘柄をスレッドプールで安全に並列取得する."""
        data_map: dict[str, pd.DataFrame] = {}
        errors: dict[str, str] = {}

        def _worker(sym: str) -> tuple[str, pd.DataFrame]:
            # キャッシュヒット時はスリープなし、新規通信時は微少ジッターを入れて429抑制
            if not (use_cache and self._find_recent_cache(sym) is not None):
                time.sleep(random.uniform(0.03, 0.12))
            return sym, self.fetch_symbol(sym, use_cache=use_cache)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_worker, sym): sym for sym in symbols}
            for fut in as_completed(futures):
                sym = futures[fut]
                try:
                    _, df = fut.result()
                    if df.empty:
                        errors[sym] = "Empty OHLCV dataframe"
                    else:
                        data_map[sym] = df
                except Exception as exc:
                    errors[sym] = str(exc)

        return data_map, errors
