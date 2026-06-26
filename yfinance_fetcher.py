"""
yfinance ベースのデータ取得モジュール
登録不要・APIキー不要・クールタイムなし

取得できるもの:
  - 日次株価（最大20年分）
  - 四半期ごとのBPS・ROE（貸借対照表・損益計算書から計算）
  - 決算発表日（近似値）

制限事項:
  - 東証の全銘柄リストは別途取得が必要（下記のTSEリスト or NIKKEI225リストを使用）
  - 財務データはIFRS基準/US GAAP混在の場合あり
  - 決算発表日はyfinanceのearnings_datesから取得（正確な開示日時ではない）

使い方:
  pip install yfinance pandas numpy
  python run_analysis_yf.py --codes 7203,9984,6758
"""

import time
import warnings
import numpy as np
import requests
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

def _fresh_ticker(ticker: str) -> yf.Ticker:
    """yfinance内部キャッシュをバイパスして最新データを取得するTickerを返す"""
    session = requests.Session()
    session.headers["User-Agent"] = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
    return yf.Ticker(ticker, session=session)

CACHE_DIR = Path("./cache_yf")
CACHE_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────
#  東証主要銘柄リスト（Nikkei225 + α）
#  J-Quantsなしで分析を始める場合のデフォルト
# ─────────────────────────────────────────
NIKKEI225_CODES = [
    # 情報・通信
    "9984","9432","9433","9434","4689","4755","3659","2432",
    # 電気機器
    "6758","6861","8035","6954","6981","6594","6857","6971","6762","6503","6502",
    # 輸送用機器
    "7203","7267","7269","7270","7201","7202","6902",
    # 機械
    "6367","6301","6326","7011","7013",
    # 化学・医薬
    "4063","4502","4519","4523","4568","4578","4183","4188",
    # 金融
    "8306","8316","8411","8604","8766","8801","8802","8031","8058","8053",
    # 小売・食品
    "9983","3382","2802","2914","2503","2501","2502",
    # 不動産・建設
    "1925","1928","5108","5101",
    # エネルギー・素材
    "5401","5411","5713","6305",
    # その他
    "7974","9022","9020","9021","8267","3289",
]

# 業種マッピング（yfinanceのsector → 日本語業種 & PER）
SECTOR_MAP = {
    "Technology":            ("情報・通信業",   30.2),
    "Consumer Cyclical":     ("小売業",         23.8),
    "Consumer Defensive":    ("食料品",         22.1),
    "Healthcare":            ("医薬品",         28.7),
    "Financial Services":    ("銀行業",         11.2),
    "Industrials":           ("機械",           20.3),
    "Basic Materials":       ("化学",           19.4),
    "Energy":                ("石油・石炭製品", 12.1),
    "Real Estate":           ("不動産業",       21.4),
    "Utilities":             ("電気・ガス業",   17.3),
    "Communication Services":("情報・通信業",   30.2),
    "Auto":                  ("輸送用機器",     12.8),
}

DEFAULT_SECTOR = ("その他",  18.0)


# ─────────────────────────────────────────
#  ユーティリティ
# ─────────────────────────────────────────
def to_ticker(code: str) -> str:
    """銘柄コードをyfinance形式に変換: 7203 → 7203.T"""
    code = str(code).strip().rstrip("0")  # 末尾の0除去（J-Quantsコードは5桁）
    if not code.endswith(".T"):
        code = code + ".T"
    return code


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.parquet"


def _load_cache(name: str, max_age_hours: float = 24.0) -> pd.DataFrame | None:
    p = _cache_path(name)
    if not p.exists():
        return None
    age = (datetime.now().timestamp() - p.stat().st_mtime) / 3600
    if age > max_age_hours:
        return None
    try:
        return pd.read_parquet(p)
    except Exception:
        return None


def _save_cache(name: str, df: pd.DataFrame):
    try:
        df.to_parquet(_cache_path(name), index=False)
    except Exception:
        pass  # キャッシュ保存失敗は無視


# ─────────────────────────────────────────
#  株価データ
# ─────────────────────────────────────────
def fetch_daily_prices(
    code: str,
    years: int = 3,
    use_cache: bool = True,
) -> pd.DataFrame:
    """日次株価（OHLCV）を取得"""
    ticker = to_ticker(code)
    cache_name = f"prices_{code}"

    if use_cache:
        cached = _load_cache(cache_name, max_age_hours=1)
        if cached is not None:
            return cached

    try:
        t = _fresh_ticker(ticker)
        df = t.history(period=f"{years}y", auto_adjust=True)
        if df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        df.columns = [c.replace(" ", "") for c in df.columns]

        # 日付をtzなしに統一（tz-awareな場合はconvert、naiveな場合はそのまま）
        if "Date" in df.columns:
            dt_col = pd.to_datetime(df["Date"])
            if dt_col.dt.tz is not None:
                df["Date"] = dt_col.dt.tz_convert(None)
            else:
                df["Date"] = dt_col

        df = df.rename(columns={"Close": "Close", "Open": "Open", "High": "High",
                                  "Low": "Low", "Volume": "Volume"})
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].sort_values("Date").reset_index(drop=True)

        _save_cache(cache_name, df)
        return df

    except Exception as e:
        print(f"  ⚠️  {code} 株価取得エラー: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────
#  財務データ（BPS・ROE計算）
# ─────────────────────────────────────────
def fetch_financial_statements(
    code: str,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    四半期BS・PLからBPS・ROEを計算して返す。
    決算発表日は earnings_dates から近似取得。
    """
    ticker = to_ticker(code)
    cache_name = f"financials_yf_{code}"

    if use_cache:
        cached = _load_cache(cache_name, max_age_hours=6)
        if cached is not None:
            return cached

    try:
        t = _fresh_ticker(ticker)

        # 四半期バランスシート
        bs = t.quarterly_balance_sheet
        # 四半期損益計算書
        pl = t.quarterly_income_stmt
        # 発行済み株式数
        shares_info = t.info.get("sharesOutstanding") or t.info.get("impliedSharesOutstanding")

        if bs is None or bs.empty or pl is None or pl.empty:
            return pd.DataFrame()

        # BS/PLの列 = 各四半期末日（降順）→昇順に並べ直す
        quarters = sorted(bs.columns.tolist())

        records = []
        for q_date in quarters:
            if q_date not in bs.columns:
                continue

            # 株主資本（優先: Total Stockholder Equity → Stockholders Equity → Common Stock Equity）
            equity = None
            for key in ["Stockholders Equity", "Total Stockholder Equity",
                        "Common Stock Equity", "Total Equity Gross Minority Interest"]:
                if key in bs.index and not pd.isna(bs.loc[key, q_date]):
                    equity = float(bs.loc[key, q_date])
                    break

            # 発行済み株式数（BSから、またはticker.infoから）
            shares = None
            for key in ["Ordinary Shares Number", "Share Issued", "Common Stock"]:
                if key in bs.index and not pd.isna(bs.loc[key, q_date]):
                    val = float(bs.loc[key, q_date])
                    if val > 1000:  # 株数は通常大きい値
                        shares = val
                        break
            if shares is None and shares_info:
                shares = float(shares_info)

            # 純利益（PLにq_dateの列がある場合のみ参照）
            net_income = None
            if q_date in pl.columns:
                for key in ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operations"]:
                    try:
                        if key in pl.index and not pd.isna(pl.loc[key, q_date]):
                            net_income = float(pl.loc[key, q_date])
                            break
                    except Exception:
                        pass

            if equity is None or shares is None or shares <= 0:
                continue
            # 負の自己資本（debt超過）は許容してBPSを記録（理論株価はNaNになる）

            bps = equity / shares
            roe = (net_income / equity) * 4 if net_income is not None else None  # 年換算 × 4

            # 決算発表日の近似（四半期末の約1〜2ヶ月後）
            q_ts = pd.Timestamp(q_date)
            q_dt = q_ts.tz_convert(None) if q_ts.tzinfo is not None else q_ts
            disclosure_date = q_dt + pd.DateOffset(days=45)

            records.append({
                "DisclosureDate": disclosure_date,
                "CurrentPeriodEndDate": q_dt,
                "BookValuePerShare": round(bps, 2),
                "ReturnOnEquity": round(roe, 4) if roe is not None else None,
                "EarningsPerShare": round(bps * roe, 2) if roe is not None else None,
                "NetIncome": net_income,
                "ShareholdersEquity": equity,
            })

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records).sort_values("DisclosureDate").reset_index(drop=True)
        _save_cache(cache_name, df)
        return df

    except Exception as e:
        print(f"  ⚠️  {code} 財務データ取得エラー: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────
#  銘柄情報（業種・会社名）
# ─────────────────────────────────────────
def fetch_stock_info(code: str, use_cache: bool = True) -> dict:
    """銘柄の基本情報を取得"""
    ticker = to_ticker(code)
    cache_name = f"info_{code}"

    # infoはJSONで保存
    cache_path = CACHE_DIR / f"{cache_name}.json"
    if use_cache and cache_path.exists():
        age = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600
        if age < 168:  # 1週間
            import json
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    try:
        t = _fresh_ticker(ticker)
        info = t.info

        sector_en = info.get("sector", "")
        sector_jp, avg_per = SECTOR_MAP.get(sector_en, DEFAULT_SECTOR)

        # 輸送用機器の判定を強化
        industry = info.get("industry", "").lower()
        if "auto" in industry or "vehicle" in industry or "motor" in industry:
            sector_jp, avg_per = "輸送用機器", 12.8

        result = {
            "code": code,
            "company_name": info.get("longName") or info.get("shortName") or code,
            "sector_en": sector_en,
            "sector": sector_jp,
            "avg_per": avg_per,
            "industry": info.get("industry", ""),
            "market_cap": info.get("marketCap"),
        }

        import json
        cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    except Exception as e:
        return {
            "code": code,
            "company_name": code,
            "sector": DEFAULT_SECTOR[0],
            "avg_per": DEFAULT_SECTOR[1],
        }


# ─────────────────────────────────────────
#  業種別PER（ダミーDataFrame）
# ─────────────────────────────────────────
def fetch_sector_per() -> pd.DataFrame:
    """analyzer.py互換のsector_per DataFrameを返す"""
    rows = []
    for sector_en, (sector_jp, per) in SECTOR_MAP.items():
        rows.append({"SectorCode": sector_en, "SectorName": sector_jp, "AveragePER": per})
    rows.append({"SectorCode": "DEFAULT", "SectorName": DEFAULT_SECTOR[0], "AveragePER": DEFAULT_SECTOR[1]})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────
#  テスト実行
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=== yfinance データ取得テスト ===")
    code = "7203"
    print(f"\n📊 {code} (トヨタ自動車) のデータを取得中...")

    info = fetch_stock_info(code)
    print(f"  会社名: {info['company_name']}")
    print(f"  業種: {info['sector']} (平均PER: {info['avg_per']})")

    prices = fetch_daily_prices(code, years=2)
    print(f"  株価データ: {len(prices)}件 ({prices['Date'].min().date()} ～ {prices['Date'].max().date()})")

    fin = fetch_financial_statements(code)
    if not fin.empty:
        print(f"  財務データ: {len(fin)}四半期")
        print(fin[["DisclosureDate", "BookValuePerShare", "ReturnOnEquity", "EarningsPerShare"]].tail(4).to_string(index=False))
    else:
        print("  財務データ: 取得できませんでした")
