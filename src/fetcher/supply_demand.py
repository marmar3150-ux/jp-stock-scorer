"""Phase 2a: JPX公式 需給（信用残・日々公表・機関空売り残高）・決算予定日取得モジュール.

すべて無料のJPX公式公開ファイル（APIキー不要）から取得し、SQLiteへ蓄積する観測モード専用。
スコア・ランク判定ロジックには一切影響を与えない。
"""

from __future__ import annotations

import io
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import openpyxl
import pypdf
import xlrd

JPX_BASE_URL = "https://www.jpx.co.jp"
MTALL_INDEX_URL = f"{JPX_BASE_URL}/markets/statistics-equities/margin/01.html"
MTDAILY_INDEX_URL = f"{JPX_BASE_URL}/markets/statistics-equities/margin/index.html"
SHORT_POS_INDEX_URL = f"{JPX_BASE_URL}/markets/public/short-selling/index.html"
EARNINGS_INDEX_URL = f"{JPX_BASE_URL}/listing/event-schedules/financial-announcement/index.html"

_USER_AGENT = "Mozilla/5.0 (compatible; jp-stock-scorer/1.2)"
_EXCEL_EPOCH = date(1899, 12, 30)

_MTALL_ROW_RE = re.compile(
    r"([0-9A-Z]{4}0)\s+[A-Z]{2}[0-9A-Z]{10}\s+株数\s*Shs\.\s*"
    r"([\d,]+)\s+(?:▲\s*)?(?:[\d,]+|-)\s+(?:[\d.]+%|\*|-)\s+([\d,]+)"
)


@dataclass
class SupplyDemandRecord:
    code: str
    date: str
    margin_buy: Optional[float] = None
    margin_sell: Optional[float] = None
    credit_ratio: Optional[float] = None
    inst_short_ratio: Optional[float] = None
    inst_short_count: int = 0
    margin_flag: str = ""
    margin_date: str = ""
    short_date: str = ""


class SupplyDemandProvider:
    """Phase 2 互換アダプタ."""

    def fetch_latest(self, codes: list[str]) -> list[SupplyDemandRecord]:
        return []


def _normalize_jpx_code(raw: Any) -> str | None:
    """JPXの4桁/5桁コード（末尾チェック桁0含む）を Yahoo形式 `XXXX.T` に正規化する."""
    if raw is None:
        return None
    if isinstance(raw, float):
        if raw.is_integer():
            s = str(int(raw))
        else:
            s = str(raw).strip()
    else:
        s = str(raw).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    s = s.upper().replace(".T", "")
    if len(s) == 5 and s.endswith("0"):
        s = s[:4]
    if re.fullmatch(r"[0-9A-Z]{4}", s):
        return f"{s}.T"
    return None


def _parse_num(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().replace(",", "").replace("▲", "-")
    if s in ("", "-", "*", "—", "N/A"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_excel_date(raw: Any) -> str | None:
    """Excelシリアル値 / datetime / YYYY/MM/DD 文字列を YYYY-MM-DD へ変換する."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        return raw.strftime("%Y-%m-%d")
    if isinstance(raw, date):
        return raw.isoformat()
    if isinstance(raw, (int, float)):
        if 20000 <= float(raw) <= 80000:
            d = _EXCEL_EPOCH + timedelta(days=int(round(float(raw))))
            return d.isoformat()
        s = str(int(raw))
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        return None
    s = str(raw).strip().replace("/", "-").replace(".", "-")
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m8 = re.search(r"(\d{4})(\d{2})(\d{2})", s)
    if m8:
        return f"{m8.group(1)}-{m8.group(2)}-{m8.group(3)}"
    return None


def _extract_date_from_url(url: str) -> str:
    m = re.search(r"(\d{4})(\d{2})(\d{2})_", url)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return ""


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_cached(
    url: str,
    cache_dir: Path,
    max_age_hours: float = 12.0,
    force_refresh: bool = False,
) -> bytes:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fname = Path(urllib.parse.urlparse(url).path).name or "jpx_file.bin"
    fpath = cache_dir / fname
    if not force_refresh and fpath.exists():
        age_sec = time.time() - fpath.stat().st_mtime
        if age_sec < max_age_hours * 3600.0 and fpath.stat().st_size > 0:
            return fpath.read_bytes()
    data = _http_get(url, timeout=25)
    if data:
        fpath.write_bytes(data)
    return data


def _discover_jpx_links(index_url: str, pattern: str) -> list[str]:
    html = _http_get(index_url, timeout=15).decode("utf-8", errors="ignore")
    out: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(pattern, html, flags=re.I):
        href = m.group(1)
        full_url = urllib.parse.urljoin(JPX_BASE_URL, href)
        if full_url not in seen:
            seen.add(full_url)
            out.append(full_url)
    return out


# ----------------------------------------------------------------------
# Pure parsers (unit-testable offline)
# ----------------------------------------------------------------------
def parse_mtall_text(
    text: str,
    target_codes: set[str],
    margin_date: str,
) -> dict[str, dict[str, Any]]:
    """JPX `mtall.pdf` 抽出テキストから対象銘柄の信用売残・買残（1株単位）を抽出する."""
    out: dict[str, dict[str, Any]] = {}
    for m in _MTALL_ROW_RE.finditer(text):
        code = _normalize_jpx_code(m.group(1))
        if not code or (target_codes and code not in target_codes):
            continue
        sell_sh = _parse_num(m.group(2))
        buy_sh = _parse_num(m.group(3))
        if sell_sh is None and buy_sh is None:
            continue
        ratio: float | None = None
        if buy_sh is not None and sell_sh is not None and sell_sh > 0:
            ratio = round(buy_sh / sell_sh, 2)
        out[code] = {
            "code": code,
            "margin_sell": sell_sh,
            "margin_buy": buy_sh,
            "credit_ratio": ratio,
            "margin_flag": "",
            "margin_date": margin_date,
        }
    return out


def parse_mtdaily_rows(
    rows: list[list[Any]],
    target_codes: set[str],
    margin_date: str,
) -> dict[str, dict[str, Any]]:
    """JPX `mtdaily.xlsx` 行リストから日々公表・規制銘柄の信用残高とフラグを抽出する."""
    col_flag = 1
    col_code = 6
    col_sell = 8
    col_buy = 11
    start_row = 0

    for idx, r in enumerate(rows[:60]):
        joined = [str(x).strip() if x is not None else "" for x in r]
        if any("売残高" in c for c in joined) and any("買残高" in c for c in joined):
            for c_i, cell in enumerate(joined):
                if cell in ("コード", "Code") and c_i <= 8:
                    col_code = c_i
                elif "売残高" in cell and col_sell == 8 and c_i >= 7 and c_i <= 11:
                    col_sell = c_i
                elif "買残高" in cell and col_buy == 11 and c_i >= 10 and c_i <= 14:
                    col_buy = c_i
            start_row = idx + 1
            break

    out: dict[str, dict[str, Any]] = {}
    for r in rows[start_row:]:
        if len(r) <= max(col_code, col_sell, col_buy):
            continue
        code = _normalize_jpx_code(r[col_code])
        if not code or (target_codes and code not in target_codes):
            continue
        sell_sh = _parse_num(r[col_sell])
        buy_sh = _parse_num(r[col_buy])
        if sell_sh is None and buy_sh is None:
            continue
        flag = str(r[col_flag]).strip() if (len(r) > col_flag and r[col_flag] is not None) else ""
        ratio: float | None = None
        if buy_sh is not None and sell_sh is not None and sell_sh > 0:
            ratio = round(buy_sh / sell_sh, 2)
        out[code] = {
            "code": code,
            "margin_sell": sell_sh,
            "margin_buy": buy_sh,
            "credit_ratio": ratio,
            "margin_flag": flag,
            "margin_date": margin_date,
        }
    return out


def parse_short_positions_rows(
    rows: list[list[Any]],
    target_codes: set[str],
) -> list[dict[str, Any]]:
    """JPX `Short_Positions.xls` 行リストから報告者別の空売り残高（%換算）を抽出する.

    報告義務消失（0.5%未満）の行も `ratio_pct = 0.0`（または実値 < 0.5）として返し、
    DB上で最新状態へ上書きできるようにする。
    """
    col_date = 1
    col_code = 2
    col_seller = 5
    col_ratio = 10
    col_shares = 11
    col_notes = 15
    start_row = 0

    for idx, r in enumerate(rows[:20]):
        joined = [str(x).strip() if x is not None else "" for x in r]
        if any("計算年月日" in c for c in joined) and any("空売り残高割合" in c for c in joined):
            for c_i, cell in enumerate(joined):
                if "計算年月日" in cell and "直近" not in cell:
                    col_date = c_i
                elif "銘柄コード" in cell:
                    col_code = c_i
                elif "商号・名称" in cell and "委託" not in cell:
                    col_seller = c_i
                elif "空売り残高割合" in cell and "直近" not in cell:
                    col_ratio = c_i
                elif "空売り残高数量" in cell:
                    col_shares = c_i
                elif cell == "備考":
                    col_notes = c_i
            start_row = idx + 2  # skip English sub-header row
            break

    out: list[dict[str, Any]] = []
    for r in rows[start_row:]:
        if len(r) <= max(col_date, col_code, col_seller, col_ratio):
            continue
        code = _normalize_jpx_code(r[col_code])
        if not code or (target_codes and code not in target_codes):
            continue
        calc_dt = _parse_excel_date(r[col_date])
        if not calc_dt:
            continue
        seller = str(r[col_seller]).strip() if r[col_seller] is not None else ""
        if not seller:
            continue
        notes = str(r[col_notes]).strip() if (len(r) > col_notes and r[col_notes] is not None) else ""
        raw_ratio = r[col_ratio]
        ratio_pct = 0.0
        if isinstance(raw_ratio, (int, float)):
            # JPX XLS stores ratios as decimal fractions (e.g. 0.0132 == 1.32%)
            ratio_pct = round(float(raw_ratio) * 100.0, 4)
        else:
            rs = str(raw_ratio or "").strip()
            low_rs = (rs + " " + notes).lower()
            if any(k in low_rs for k in ("未満", "消失", "below")):
                ratio_pct = 0.0
            elif rs.endswith("%"):
                parsed = _parse_num(rs[:-1])
                ratio_pct = round(parsed, 4) if parsed is not None else 0.0
            else:
                parsed = _parse_num(rs)
                if parsed is not None:
                    ratio_pct = round(parsed * 100.0 if parsed < 0.25 else parsed, 4)
        shares = _parse_num(r[col_shares]) if len(r) > col_shares else 0.0
        out.append(
            {
                "code": code,
                "seller_name": seller,
                "calc_date": calc_dt,
                "ratio_pct": ratio_pct,
                "shares": shares or 0.0,
            }
        )
    return out


def parse_earnings_rows(
    rows: list[list[Any]],
    target_codes: set[str],
    updated_at: str,
) -> list[dict[str, Any]]:
    """JPX `kessan*.xlsx` 行リストから決算発表予定日を抽出する."""
    col_date = 0
    col_code = 1
    col_period = 7
    start_row = 0

    for idx, r in enumerate(rows[:20]):
        joined = [str(x).strip() if x is not None else "" for x in r]
        if any("決算発表予定日" in c for c in joined) and any("コード" in c for c in joined):
            for c_i, cell in enumerate(joined):
                if "決算発表予定日" in cell:
                    col_date = c_i
                elif "コード" in cell:
                    col_code = c_i
                elif "種別" in cell:
                    col_period = c_i
            start_row = idx + 1
            break

    out: list[dict[str, Any]] = []
    for r in rows[start_row:]:
        if len(r) <= max(col_date, col_code):
            continue
        code = _normalize_jpx_code(r[col_code])
        if not code or (target_codes and code not in target_codes):
            continue
        ann_dt = _parse_excel_date(r[col_date])
        if not ann_dt:
            continue
        period = str(r[col_period]).strip() if (len(r) > col_period and r[col_period] is not None) else ""
        out.append(
            {
                "code": code,
                "announcement_date": ann_dt,
                "fiscal_period": period,
                "updated_at": updated_at,
            }
        )
    return out


def _read_xlsx_rows(data: bytes) -> list[list[Any]]:
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    try:
        ws = wb.active
        return [list(row) for row in ws.iter_rows(values_only=True)]
    finally:
        wb.close()


class JPXSupplyDemandFetcher:
    """JPX公式3データ（信用残・機関空売り・決算予定日）を安全に取得・蓄積する."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def fetch_mtall_margin(
        self,
        target_codes: set[str],
        force_refresh: bool = False,
    ) -> dict[str, dict[str, Any]]:
        links = _discover_jpx_links(MTALL_INDEX_URL, r'href="([^"]+\d{8}_mtall\.pdf)"')
        if not links:
            return {}
        url = links[0]
        margin_date = _extract_date_from_url(url)
        data = _download_cached(url, self.cache_dir, max_age_hours=12.0, force_refresh=force_refresh)
        reader = pypdf.PdfReader(io.BytesIO(data))
        merged: dict[str, dict[str, Any]] = {}
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt:
                merged.update(parse_mtall_text(txt, target_codes=target_codes, margin_date=margin_date))
        return merged

    def fetch_mtdaily_margin(
        self,
        target_codes: set[str],
        force_refresh: bool = False,
    ) -> dict[str, dict[str, Any]]:
        links = _discover_jpx_links(MTDAILY_INDEX_URL, r'href="([^"]+\d{8}_mtdaily\.xlsx)"')
        if not links:
            return {}
        url = links[0]
        margin_date = _extract_date_from_url(url)
        data = _download_cached(url, self.cache_dir, max_age_hours=8.0, force_refresh=force_refresh)
        rows = _read_xlsx_rows(data)
        return parse_mtdaily_rows(rows, target_codes=target_codes, margin_date=margin_date)

    def fetch_short_positions(
        self,
        target_codes: set[str],
        max_files: int = 5,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        links = _discover_jpx_links(SHORT_POS_INDEX_URL, r'href="([^"]+\d{8}_Short_Positions\.xls)"')
        if not links:
            return []
        # 古い順から新しい順へ処理し、最新開示で上書きする
        selected = list(reversed(links[:max_files]))
        out: list[dict[str, Any]] = []
        for url in selected:
            data = _download_cached(url, self.cache_dir, max_age_hours=12.0, force_refresh=force_refresh)
            wb = xlrd.open_workbook(file_contents=data)
            sh = wb.sheet_by_index(0)
            rows = [[sh.cell_value(r, c) for c in range(sh.ncols)] for r in range(sh.nrows)]
            out.extend(parse_short_positions_rows(rows, target_codes=target_codes))
        return out

    def fetch_earnings_schedule(
        self,
        target_codes: set[str],
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        links = _discover_jpx_links(EARNINGS_INDEX_URL, r'href="([^"]+kessan[^"]+\.xlsx)"')
        if not links:
            return []
        updated_at = datetime.now(timezone.utc).isoformat()
        out: list[dict[str, Any]] = []
        for url in links:
            data = _download_cached(url, self.cache_dir, max_age_hours=24.0, force_refresh=force_refresh)
            rows = _read_xlsx_rows(data)
            out.extend(parse_earnings_rows(rows, target_codes=target_codes, updated_at=updated_at))
        return out

    def sync_to_repository(
        self,
        repo: Any,
        target_codes: set[str],
        as_of_date: str,
        force_refresh: bool = False,
    ) -> dict[str, int]:
        """全フィードを独立した try/except で取得し、SQLiteへ安全に蓄積する."""
        stats = {
            "margin_count": 0,
            "mtdaily_count": 0,
            "short_filings": 0,
            "short_stocks": 0,
            "earnings_count": 0,
        }

        margin_map: dict[str, dict[str, Any]] = {}
        try:
            margin_map = self.fetch_mtall_margin(target_codes, force_refresh=force_refresh)
        except Exception as exc:
            print(f"  [WARN] JPX信用残(mtall.pdf)取得スキップ: {exc}")

        try:
            daily_map = self.fetch_mtdaily_margin(target_codes, force_refresh=force_refresh)
            stats["mtdaily_count"] = len(daily_map)
            for code, rec in daily_map.items():
                base = margin_map.get(code)
                if base is None or rec["margin_date"] >= base["margin_date"]:
                    margin_map[code] = rec
                elif rec["margin_flag"]:
                    base["margin_flag"] = rec["margin_flag"]
        except Exception as exc:
            print(f"  [WARN] JPX日々公表信用残(mtdaily.xlsx)取得スキップ: {exc}")

        try:
            filings = self.fetch_short_positions(target_codes, max_files=5, force_refresh=force_refresh)
            if filings:
                stats["short_filings"] = repo.upsert_inst_short_positions(filings)
        except Exception as exc:
            print(f"  [WARN] JPX機関空売り(Short_Positions.xls)取得スキップ: {exc}")

        inst_shorts: dict[str, dict[str, Any]] = {}
        try:
            inst_shorts = repo.get_aggregated_inst_shorts(as_of_date=as_of_date, lookback_days=90)
            stats["short_stocks"] = len(inst_shorts)
        except Exception as exc:
            print(f"  [WARN] 機関空売り集計スキップ: {exc}")

        combined_codes = set(margin_map.keys()) | set(inst_shorts.keys())
        sd_rows: list[dict[str, Any]] = []
        for code in sorted(combined_codes):
            mg = margin_map.get(code) or {}
            sh = inst_shorts.get(code) or {}
            sd_rows.append(
                {
                    "code": code,
                    "date": as_of_date,
                    "margin_buy": mg.get("margin_buy"),
                    "margin_sell": mg.get("margin_sell"),
                    "credit_ratio": mg.get("credit_ratio"),
                    "inst_short_ratio": sh.get("inst_short_ratio"),
                    "inst_short_count": int(sh.get("inst_short_count") or 0),
                    "margin_flag": str(mg.get("margin_flag") or ""),
                    "margin_date": str(mg.get("margin_date") or ""),
                    "short_date": str(sh.get("short_date") or ""),
                }
            )
        if sd_rows:
            stats["margin_count"] = repo.upsert_supply_demand_weekly(sd_rows)

        try:
            earn_rows = self.fetch_earnings_schedule(target_codes, force_refresh=force_refresh)
            if earn_rows:
                stats["earnings_count"] = repo.upsert_earnings_schedule(earn_rows)
        except Exception as exc:
            print(f"  [WARN] JPX決算予定(kessan*.xlsx)取得スキップ: {exc}")

        return stats
