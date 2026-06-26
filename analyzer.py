"""
理論株価・乖離率分析エンジン

理論株価 = 業種平均PER × EPS    (EPS = BPS × ROE)
乖離率   = (実際株価 - 理論株価) / 理論株価 × 100  [%]

決算短信発表前後の値動きパターンを分析し、投資推奨スコアを算出する。
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Optional


# ─────────────────────────────────────────
#  データ構造
# ─────────────────────────────────────────
@dataclass
class EarningsEvent:
    """1件の決算短信イベント"""
    code: str
    company_name: str
    disclosure_date: str          # 発表日
    period_end: str               # 決算期末
    eps: float                    # EPS (BPS × ROE)
    bps: float
    roe: float
    sector_per: float             # 業種平均PER
    theoretical_price: float      # 理論株価
    actual_price_on_date: float   # 発表日終値
    deviation_pct: float          # 乖離率 (%)
    price_change_5d: float        # 発表後5営業日リターン
    price_change_20d: float       # 発表後20営業日リターン
    price_change_60d: float       # 発表後60営業日リターン
    pre_window_prices: list       # 発表前20日の株価リスト
    post_window_prices: list      # 発表後60日の株価リスト


@dataclass
class StockAnalysis:
    """1銘柄の分析結果"""
    code: str
    company_name: str
    sector: str
    latest_theoretical_price: float
    latest_actual_price: float
    latest_deviation_pct: float
    recommendation_score: float   # -100〜+100
    recommendation_label: str
    events: list[EarningsEvent]
    avg_post5d_return: float      # 平均発表後5日リターン
    avg_post20d_return: float
    hit_rate_convergence: float   # 理論株価へ収束した比率 (%)


# ─────────────────────────────────────────
#  分析関数
# ─────────────────────────────────────────
def calc_theoretical_price(bps: float, roe: float, sector_per: float) -> float:
    """
    理論株価 = 業種平均PER × BPS × ROE
    EPS≤0（赤字）の場合は PBR基準の簡易理論株価(BPS×0.8)を使用してNaNを回避
    """
    if pd.isna(bps) or pd.isna(roe) or pd.isna(sector_per):
        return np.nan
    eps = bps * roe
    if eps <= 0:
        # 赤字企業: BPS × 0.8 を下値目安として使用
        return round(bps * 0.8, 1) if bps > 0 else np.nan
    return round(sector_per * eps, 1)


def calc_deviation_pct(actual: float, theoretical: float) -> float:
    """乖離率 = (実際 - 理論) / 理論 × 100"""
    if np.isnan(theoretical) or theoretical == 0:
        return np.nan
    return round((actual - theoretical) / theoretical * 100, 2)


def get_price_on_date(prices_df: pd.DataFrame, target_date: pd.Timestamp) -> Optional[float]:
    """指定日またはその直後の営業日の終値を返す"""
    subset = prices_df[prices_df["Date"] >= target_date]
    if subset.empty:
        return None
    return float(subset.iloc[0]["Close"])


def calc_return_after_n_days(
    prices_df: pd.DataFrame,
    base_date: pd.Timestamp,
    n_biz_days: int
) -> Optional[float]:
    """base_dateから n営業日後のリターン(%)"""
    after = prices_df[prices_df["Date"] >= base_date].reset_index(drop=True)
    if len(after) < n_biz_days + 1:
        return None
    base_price = float(after.iloc[0]["Close"])
    target_price = float(after.iloc[n_biz_days]["Close"])
    if base_price == 0:
        return None
    return round((target_price - base_price) / base_price * 100, 2)


def get_price_window(
    prices_df: pd.DataFrame,
    base_date: pd.Timestamp,
    pre_days: int = 20,
    post_days: int = 60
) -> tuple[list, list]:
    """発表前後の株価リストを返す（インデックス相対値）"""
    idx = prices_df[prices_df["Date"] >= base_date].index
    if len(idx) == 0:
        return [], []
    base_idx = idx[0]
    base_price = float(prices_df.loc[base_idx, "Close"])

    pre_start = max(0, base_idx - pre_days)
    pre_prices = prices_df.loc[pre_start:base_idx, "Close"].tolist()
    post_prices = prices_df.loc[base_idx:base_idx + post_days, "Close"].tolist()

    # 相対リターンに変換（発表日=0基準）
    def to_rel(prices, base):
        return [round((p - base) / base * 100, 2) for p in prices]

    return to_rel(pre_prices, base_price), to_rel(post_prices, base_price)


def analyze_stock(
    code: str,
    company_name: str,
    sector_code: str,
    sector_name: str,
    financials_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    sector_per_df: pd.DataFrame,
) -> Optional[StockAnalysis]:
    """1銘柄の全決算イベントを分析"""

    if financials_df.empty or prices_df.empty:
        return None

    # 業種平均PER取得
    per_row = sector_per_df[sector_per_df["SectorCode"] == sector_code]
    if per_row.empty:
        sector_per = 20.0  # デフォルト
    else:
        sector_per = float(per_row.iloc[0]["AveragePER"])

    events = []

    for _, row in financials_df.iterrows():
        disc_date = row.get("DisclosureDate")
        bps = row.get("BookValuePerShare")
        roe = row.get("ReturnOnEquity")

        if pd.isna(disc_date) or pd.isna(bps):
            continue

        # ROEがNaNの場合は0として処理
        if roe is None or (isinstance(roe, float) and np.isnan(roe)):
            roe = 0.0

        # ROEが%表記の場合は小数に変換
        if abs(roe) > 1:
            roe = roe / 100.0

        eps = bps * roe
        theoretical = calc_theoretical_price(bps, roe, sector_per)
        # 理論株価がNaN（赤字・負の自己資本等）でも株価データがあればイベントとして記録する

        actual = get_price_on_date(prices_df, disc_date)
        if actual is None:
            continue

        deviation = calc_deviation_pct(actual, theoretical)
        r5 = calc_return_after_n_days(prices_df, disc_date, 5)
        r20 = calc_return_after_n_days(prices_df, disc_date, 20)
        r60 = calc_return_after_n_days(prices_df, disc_date, 60)
        pre_w, post_w = get_price_window(prices_df, disc_date, 20, 60)

        event = EarningsEvent(
            code=code,
            company_name=company_name,
            disclosure_date=disc_date.strftime("%Y-%m-%d"),
            period_end=str(row.get("CurrentPeriodEndDate", ""))[:10],
            eps=round(float(eps), 1),
            bps=round(float(bps), 1),
            roe=round(float(roe) * 100, 2),  # % 表記で保存
            sector_per=sector_per,
            theoretical_price=theoretical,
            actual_price_on_date=round(actual, 1),
            deviation_pct=deviation if deviation is not None else float("nan"),
            price_change_5d=r5 if r5 is not None else float("nan"),
            price_change_20d=r20 if r20 is not None else float("nan"),
            price_change_60d=r60 if r60 is not None else float("nan"),
            pre_window_prices=pre_w,
            post_window_prices=post_w,
        )
        events.append(event)

    if not events:
        return None

    # ────────────────────────────────
    #  投資推奨スコア計算
    # ────────────────────────────────
    latest = events[-1]
    deviation = latest.deviation_pct

    # スコア要素1: 乖離率（割安なら+、割高なら-）
    # -30%以上割安で+50, +30%以上割高で-50 にリニアマッピング
    if not np.isnan(deviation):
        score_deviation = np.clip(-deviation * 1.5, -50, 50)
    else:
        score_deviation = 0

    # スコア要素2: 発表後収束パターン（割安で株価が上昇した比率）
    convergence_signals = []
    for e in events:
        if np.isnan(e.deviation_pct) or np.isnan(e.price_change_20d):
            continue
        # 割安(乖離率<-10%)かつ発表後上昇 → 収束成功
        if e.deviation_pct < -10 and e.price_change_20d > 0:
            convergence_signals.append(1)
        elif e.deviation_pct > 10 and e.price_change_20d < 0:
            convergence_signals.append(1)
        else:
            convergence_signals.append(0)

    hit_rate = (sum(convergence_signals) / len(convergence_signals) * 100) if convergence_signals else 50.0
    score_convergence = (hit_rate - 50) * 0.5  # -25〜+25

    # スコア要素3: ROEトレンド（直近3期）
    recent_roes = [e.roe for e in events[-3:] if not np.isnan(e.roe)]
    if len(recent_roes) >= 2:
        roe_trend = recent_roes[-1] - recent_roes[0]
        score_roe = np.clip(roe_trend * 2, -25, 25)
    else:
        score_roe = 0

    total_score = round(score_deviation + score_convergence + score_roe, 1)
    total_score = float(np.clip(total_score, -100, 100))

    if total_score >= 30:
        label = "強い買い推奨"
    elif total_score >= 10:
        label = "買い"
    elif total_score >= -10:
        label = "中立"
    elif total_score >= -30:
        label = "売り"
    else:
        label = "強い売り推奨"

    # 平均リターン
    r5_list = [e.price_change_5d for e in events if not np.isnan(e.price_change_5d)]
    r20_list = [e.price_change_20d for e in events if not np.isnan(e.price_change_20d)]

    return StockAnalysis(
        code=code,
        company_name=company_name,
        sector=sector_name,
        latest_theoretical_price=latest.theoretical_price,
        latest_actual_price=latest.actual_price_on_date,
        latest_deviation_pct=latest.deviation_pct,
        recommendation_score=total_score,
        recommendation_label=label,
        events=events,
        avg_post5d_return=round(np.mean(r5_list), 2) if r5_list else float("nan"),
        avg_post20d_return=round(np.mean(r20_list), 2) if r20_list else float("nan"),
        hit_rate_convergence=round(hit_rate, 1),
    )


# ─────────────────────────────────────────
#  結果をJSON変換（ダッシュボード用）
# ─────────────────────────────────────────
def analysis_to_dict(analysis: StockAnalysis) -> dict:
    """StockAnalysisをJSONシリアライズ可能なdictに変換"""
    d = {
        "code": analysis.code,
        "company_name": analysis.company_name,
        "sector": analysis.sector,
        "latest_theoretical_price": analysis.latest_theoretical_price,
        "latest_actual_price": analysis.latest_actual_price,
        "latest_deviation_pct": analysis.latest_deviation_pct,
        "recommendation_score": analysis.recommendation_score,
        "recommendation_label": analysis.recommendation_label,
        "avg_post5d_return": analysis.avg_post5d_return,
        "avg_post20d_return": analysis.avg_post20d_return,
        "hit_rate_convergence": analysis.hit_rate_convergence,
        "events": [
            {
                "disclosure_date": e.disclosure_date,
                "period_end": e.period_end,
                "eps": e.eps,
                "bps": e.bps,
                "roe": e.roe,
                "sector_per": e.sector_per,
                "theoretical_price": e.theoretical_price,
                "actual_price_on_date": e.actual_price_on_date,
                "deviation_pct": e.deviation_pct,
                "price_change_5d": e.price_change_5d,
                "price_change_20d": e.price_change_20d,
                "price_change_60d": e.price_change_60d,
                "pre_window_prices": e.pre_window_prices,
                "post_window_prices": e.post_window_prices,
            }
            for e in analysis.events
        ],
    }
    # NaN → null
    def fix_nan(obj):
        if isinstance(obj, dict):
            return {k: fix_nan(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [fix_nan(v) for v in obj]
        elif isinstance(obj, float) and np.isnan(obj):
            return None
        return obj

    return fix_nan(d)
