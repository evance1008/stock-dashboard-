"""
テクニカル指標計算モジュール

対応指標:
  - 移動平均 (MA5, MA25, MA75)
  - EMA (EMA12, EMA26)
  - RSI (14日)
  - MACD (12, 26, 9)
  - ボリンジャーバンド (20日, ±2σ)
  - 出来高移動平均 (Vol MA20)
"""

import numpy as np
import pandas as pd


def calc_ma(prices: pd.Series, window: int) -> float:
    """単純移動平均"""
    if len(prices) < window:
        return None
    return round(float(prices.iloc[-window:].mean()), 2)


def calc_ema(prices: pd.Series, span: int) -> pd.Series:
    """指数移動平均"""
    return prices.ewm(span=span, adjust=False).mean()


def calc_rsi(prices: pd.Series, period: int = 14) -> float:
    """RSI (Relative Strength Index)"""
    if len(prices) < period + 1:
        return None
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 1) if not pd.isna(val) else None


def calc_macd(prices: pd.Series, fast=12, slow=26, signal=9) -> dict:
    """MACD"""
    if len(prices) < slow + signal:
        return {"macd": None, "signal": None, "histogram": None}
    ema_fast = calc_ema(prices, fast)
    ema_slow = calc_ema(prices, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return {
        "macd": round(float(macd_line.iloc[-1]), 2),
        "signal": round(float(signal_line.iloc[-1]), 2),
        "histogram": round(float(histogram.iloc[-1]), 2),
    }


def calc_bollinger(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> dict:
    """ボリンジャーバンド"""
    if len(prices) < window:
        return {"upper": None, "middle": None, "lower": None, "position": None}
    rolling = prices.rolling(window)
    middle = rolling.mean().iloc[-1]
    std = rolling.std().iloc[-1]
    upper = middle + num_std * std
    lower = middle - num_std * std
    current = prices.iloc[-1]
    # バンド内での位置 (0=下限, 0.5=中央, 1=上限)
    band_width = upper - lower
    position = float((current - lower) / band_width) if band_width != 0 else 0.5
    position = round(max(0.0, min(1.0, position)), 3)
    return {
        "upper": round(float(upper), 1),
        "middle": round(float(middle), 1),
        "lower": round(float(lower), 1),
        "position": position,
    }


def calc_volume_ma(volumes: pd.Series, window: int = 20) -> float:
    """出来高移動平均"""
    if len(volumes) < window:
        return None
    return round(float(volumes.iloc[-window:].mean()), 0)


def calc_technical_score(indicators: dict) -> dict:
    """
    テクニカル指標からスコアを算出 (-30〜+30)
    各指標を正規化して合計する
    """
    score = 0.0
    details = {}

    # RSI スコア (-10〜+10)
    rsi = indicators.get("rsi")
    if rsi is not None:
        if rsi <= 30:
            s = 10.0  # 売られすぎ → 買いシグナル
        elif rsi <= 40:
            s = 5.0
        elif rsi <= 60:
            s = 0.0  # 中立
        elif rsi <= 70:
            s = -5.0
        else:
            s = -10.0  # 買われすぎ → 売りシグナル
        score += s
        details["rsi_score"] = s

    # MACD スコア (-10〜+10)
    macd = indicators.get("macd")
    macd_signal = indicators.get("macd_signal")
    macd_hist = indicators.get("macd_histogram")
    if macd is not None and macd_signal is not None:
        if macd > macd_signal and macd_hist and macd_hist > 0:
            s = 10.0  # ゴールデンクロス・上昇
        elif macd > macd_signal:
            s = 5.0
        elif macd < macd_signal and macd_hist and macd_hist < 0:
            s = -10.0  # デッドクロス・下降
        else:
            s = -5.0
        score += s
        details["macd_score"] = s

    # ボリンジャーバンド スコア (-10〜+10)
    bb_pos = indicators.get("bb_position")
    if bb_pos is not None:
        # 下限付近は買い、上限付近は売り
        s = round((0.5 - bb_pos) * 20, 1)  # 0→+10, 0.5→0, 1→-10
        s = max(-10.0, min(10.0, s))
        score += s
        details["bb_score"] = s

    return {
        "total": round(score, 1),
        "details": details,
    }


def add_technical_indicators(stock_data: dict, prices_df: pd.DataFrame) -> dict:
    """
    1銘柄分のstock_dataにテクニカル指標を追加して返す

    prices_df: Date, Open, High, Low, Close, Volume を含むDataFrame
    """
    if prices_df.empty or "Close" not in prices_df.columns:
        return stock_data

    close = prices_df["Close"].dropna()
    volume = prices_df.get("Volume", pd.Series(dtype=float)).dropna()

    # 移動平均
    ma5 = calc_ma(close, 5)
    ma25 = calc_ma(close, 25)
    ma75 = calc_ma(close, 75)
    ema12 = float(calc_ema(close, 12).iloc[-1]) if len(close) >= 12 else None
    ema26 = float(calc_ema(close, 26).iloc[-1]) if len(close) >= 26 else None

    # RSI
    rsi = calc_rsi(close)

    # MACD
    macd_result = calc_macd(close)

    # ボリンジャーバンド
    bb_result = calc_bollinger(close)

    # 出来高移動平均
    vol_ma20 = calc_volume_ma(volume, 20) if not volume.empty else None

    # 現在値
    current_price = round(float(close.iloc[-1]), 1) if not close.empty else None

    indicators = {
        "current_price": current_price,
        "ma5": ma5,
        "ma25": ma25,
        "ma75": ma75,
        "ema12": round(ema12, 2) if ema12 else None,
        "ema26": round(ema26, 2) if ema26 else None,
        "rsi": rsi,
        "macd": macd_result["macd"],
        "macd_signal": macd_result["signal"],
        "macd_histogram": macd_result["histogram"],
        "bb_upper": bb_result["upper"],
        "bb_middle": bb_result["middle"],
        "bb_lower": bb_result["lower"],
        "bb_position": bb_result["position"],
        "vol_ma20": vol_ma20,
        # チャート用の直近データ（最大120営業日）
        "price_history": _extract_price_history(prices_df, days=120),
    }

    # テクニカルスコア
    tech_score = calc_technical_score(indicators)
    indicators["technical_score"] = tech_score["total"]
    indicators["technical_score_details"] = tech_score["details"]

    stock_data["technical"] = indicators

    # 統合スコアを更新（理論株価スコア × 0.6 + テクニカルスコア × 0.4）
    original_score = stock_data.get("recommendation_score", 0) or 0
    # 元のスコアは純粋に理論株価ベースなのでそのまま使用
    technical_component = tech_score["total"] / 30 * 40  # 正規化して40点満点に
    theoretical_component = original_score * 0.6
    new_score = round(
        max(-100, min(100, theoretical_component + technical_component)), 1
    )
    stock_data["recommendation_score_v2"] = new_score  # テクニカル込みスコア
    stock_data["recommendation_label_v2"] = _score_to_label(new_score)

    return stock_data


def _extract_price_history(prices_df: pd.DataFrame, days: int = 120) -> list:
    """チャート描画用の価格履歴（最大days日分）"""
    df = prices_df.tail(days).copy()
    result = []
    for _, row in df.iterrows():
        date = row.get("Date")
        close = row.get("Close")
        volume = row.get("Volume")
        if pd.isna(close):
            continue
        result.append({
            "date": str(date)[:10] if date is not None else None,
            "close": round(float(close), 1),
            "volume": int(volume) if volume is not None and not pd.isna(volume) else None,
        })
    return result


def _score_to_label(score: float) -> str:
    if score >= 30:
        return "強い買い推奨"
    elif score >= 10:
        return "買い"
    elif score >= -10:
        return "中立"
    elif score >= -30:
        return "売り"
    else:
        return "強い売り推奨"


# ─────────────────────────────────────────
#  バッチ処理（run_analysis_yf.py から呼ぶ）
# ─────────────────────────────────────────
def enrich_dashboard_data(
    dashboard_json_path: str,
    prices_fetcher,
) -> None:
    """
    既存のdashboard_data.jsonを読み込み、テクニカル指標を追加して上書き保存する

    prices_fetcher: コードを受け取り prices_df を返す callable
    """
    import json
    from pathlib import Path

    path = Path(dashboard_json_path)
    if not path.exists():
        print(f"ファイルが見つかりません: {path}")
        return

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    stocks = data.get("stocks", [])
    total = len(stocks)
    print(f"テクニカル指標を計算中: {total}銘柄")

    for i, stock in enumerate(stocks):
        code = stock["code"]
        try:
            prices_df = prices_fetcher(code)
            stocks[i] = add_technical_indicators(stock, prices_df)
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{total} 完了")
        except Exception as e:
            print(f"  ⚠️  {code}: {e}")

    data["stocks"] = stocks
    data["technical_updated_at"] = __import__("datetime").datetime.now().isoformat()

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"✅ テクニカル指標追加完了 → {path}")
