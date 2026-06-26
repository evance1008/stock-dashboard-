"""
yfinanceを使った分析実行スクリプト
登録不要・APIキー不要

使い方:
  # まずライブラリをインストール
  pip install yfinance pandas numpy

  # Nikkei225主要銘柄で分析
  python run_analysis_yf.py

  # 特定銘柄のみ
  python run_analysis_yf.py --codes 7203,9984,6758

  # 取得年数を変更（デフォルト3年）
  python run_analysis_yf.py --years 5
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

from yfinance_fetcher import (
    fetch_daily_prices,
    fetch_financial_statements,
    fetch_stock_info,
    fetch_sector_per,
    NIKKEI225_CODES,
)
from analyzer import analyze_stock, analysis_to_dict


def run(codes: list[str], years: int = 3) -> list[dict]:
    sector_per_df = fetch_sector_per()
    results = []
    total = len(codes)

    for i, code in enumerate(codes):
        print(f"[{i+1}/{total}] {code} 取得中...", end=" ")

        # 銘柄情報
        info = fetch_stock_info(code)
        company_name = info["company_name"]
        sector = info["sector"]
        avg_per = info["avg_per"]

        # 株価・財務データ
        prices_df = fetch_daily_prices(code, years=years)
        fin_df = fetch_financial_statements(code)

        if prices_df.empty or fin_df.empty:
            print(f"スキップ（データなし）")
            time.sleep(0.5)
            continue

        # sector_per_dfにこの銘柄用のエントリを追加
        import pandas as pd
        extra = pd.DataFrame([{
            "SectorCode": code,
            "SectorName": sector,
            "AveragePER": avg_per,
        }])
        spdf = pd.concat([sector_per_df, extra], ignore_index=True)

        analysis = analyze_stock(
            code=code,
            company_name=company_name,
            sector_code=code,       # yfinanceはコードをセクターキーとして使用
            sector_name=sector,
            financials_df=fin_df,
            prices_df=prices_df,
            sector_per_df=spdf,
        )

        if analysis:
            results.append(analysis_to_dict(analysis))
            score = analysis.recommendation_score
            label = analysis.recommendation_label
            dev = analysis.latest_deviation_pct
            print(f"✅ {company_name}  乖離率:{dev:+.1f}%  スコア:{score:+.0f}({label})")
        else:
            print(f"スキップ（分析失敗）")

        time.sleep(0.3)  # Yahoo! Finance への負荷軽減

    return results


def main():
    parser = argparse.ArgumentParser(description="yfinance版 日本株理論株価分析")
    parser.add_argument("--codes", help="カンマ区切りの銘柄コード (例: 7203,9984)")
    parser.add_argument("--years", type=int, default=3, help="取得する株価の年数（デフォルト: 3）")
    parser.add_argument("--output", default="dashboard_data.json")
    args = parser.parse_args()

    codes = args.codes.split(",") if args.codes else NIKKEI225_CODES
    print(f"📊 分析対象: {len(codes)}銘柄 / データ期間: 過去{args.years}年\n")

    results = run(codes, years=args.years)

    output = {
        "generated_at": datetime.now().isoformat(),
        "is_demo": False,
        "data_source": "yfinance (Yahoo! Finance)",
        "total_stocks": len(results),
        "stocks": results,
    }

    out_path = Path(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 完了: {len(results)}銘柄 → {out_path}")

    # テクニカル指標を追加
    print("\n📐 テクニカル指標を計算中...")
    try:
        from technical import enrich_dashboard_data
        enrich_dashboard_data(str(out_path), fetch_daily_prices)
    except Exception as e:
        print(f"  ⚠️  テクニカル指標計算エラー: {e}")

    print("   dashboard.html をブラウザで開いてください。")
    print(f"   または python server.py を起動してアクセスしてください。")


if __name__ == "__main__":
    main()
