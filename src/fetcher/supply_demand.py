"""Phase 2 拡張用: JPX 信用残・機関空売り残高データ取得インターフェース（スタブ）."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class SupplyDemandRecord:
    code: str
    date: str
    margin_buy: Optional[float] = None
    margin_sell: Optional[float] = None
    credit_ratio: Optional[float] = None
    inst_short_ratio: Optional[float] = None


class SupplyDemandProvider:
    """Phase 2 で J-Quants / JPX 週次信用残CSV等を接続するための抽象アダプタ."""

    def fetch_latest(self, codes: list[str]) -> list[SupplyDemandRecord]:
        # Phase 1 では空リストを返し、テクニカル本体への影響を出さない
        return []
