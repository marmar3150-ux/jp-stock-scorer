"""東証呼値（ティックサイズ）および通貨別価格丸めユーティリティ."""

from __future__ import annotations

import math


def get_tse_tick_size(price: float) -> float:
    """東証プライム/標準呼値単位（TOPIX100対象外の一般通常呼値準拠、安全側標準テーブル）を返す。"""
    if price <= 3_000:
        return 1.0
    if price <= 5_000:
        return 5.0
    if price <= 30_000:
        return 10.0
    if price <= 50_000:
        return 50.0
    if price <= 300_000:
        return 100.0
    if price <= 500_000:
        return 500.0
    return 1_000.0


def round_to_tick(
    price: float,
    currency: str = "JPY",
    direction: str = "nearest",
) -> float:
    """価格を通貨・東証呼値単位に丸める。

    Args:
        price: 元の価格
        currency: 'JPY' または 'USD'
        direction: 'nearest' | 'up' | 'down'
    """
    if not math.isfinite(price) or price <= 0:
        return max(0.0, round(float(price), 2)) if math.isfinite(price) else 0.0

    if currency.upper() == "USD":
        step = 0.01
    else:
        step = get_tse_tick_size(price)

    ratio = price / step
    if direction == "up":
        val = math.ceil(ratio - 1e-9) * step
    elif direction == "down":
        val = math.floor(ratio + 1e-9) * step
    else:
        val = round(ratio) * step

    if step >= 1.0:
        return float(round(val, 1)) if step < 1.0 else float(int(round(val)))
    return round(val, 2)


def add_ticks(price: float, ticks: int, currency: str = "JPY") -> float:
    """指定価格から N ティック上下させた価格を返す。"""
    step = 0.01 if currency.upper() == "USD" else get_tse_tick_size(price)
    base = round_to_tick(price, currency=currency, direction="nearest")
    return round_to_tick(base + ticks * step, currency=currency, direction="nearest")
