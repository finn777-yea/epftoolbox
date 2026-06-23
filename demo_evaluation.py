"""
Quick evaluation demo using pre-computed forecasts (no training required).

Loads DNN and LEAR ensemble forecasts for all 5 markets from the local
forecasts/ folder, computes MAE / sMAPE, and runs the Diebold-Mariano test
to check whether the two models are statistically different.

Run from the repo root:
    .venv/bin/python demo_evaluation.py
"""

import pandas as pd
from epftoolbox.data import read_data
from epftoolbox.evaluation import MAE, sMAPE, DM

MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
FORECAST_DIR = "forecasts"
DATASETS_DIR = "evaluation"


def evaluate_market(market: str) -> dict:
    forecast_path = f"{FORECAST_DIR}/Forecasts_{market}_DNN_LEAR_ensembles.csv"
    forecast = pd.read_csv(forecast_path, index_col=0)
    forecast.index = pd.to_datetime(forecast.index)

    _, df_test = read_data(
        path=DATASETS_DIR,
        dataset=market,
        begin_test_date=forecast.index[0],
        end_test_date=forecast.index[-1],
    )
    real_price = df_test.loc[:, ["Price"]]

    fc_dnn  = forecast[["DNN Ensemble"]]
    fc_lear = forecast[["LEAR Ensemble"]]

    mae_dnn   = MAE(p_pred=fc_dnn,  p_real=real_price)
    mae_lear  = MAE(p_pred=fc_lear, p_real=real_price)
    smape_dnn  = sMAPE(p_pred=fc_dnn,  p_real=real_price)
    smape_lear = sMAPE(p_pred=fc_lear, p_real=real_price)

    # Multivariate DM: single p-value testing the joint null across all 24 hours
    dm_pval_multi = float(DM(
        p_real=real_price.values.reshape(-1, 24),
        p_pred_1=fc_lear.values.reshape(-1, 24),
        p_pred_2=fc_dnn.values.reshape(-1, 24),
        norm=1,
        version="multivariate",
    ))

    # Univariate DM: array of 24 per-hour p-values
    dm_pvals_uni = DM(
        p_real=real_price.values.reshape(-1, 24),
        p_pred_1=fc_lear.values.reshape(-1, 24),
        p_pred_2=fc_dnn.values.reshape(-1, 24),
        norm=1,
        version="univariate",
    )
    sig_hours = int((dm_pvals_uni < 0.05).sum())

    return {
        "market":       market,
        "MAE_DNN":      round(mae_dnn,        3),
        "MAE_LEAR":     round(mae_lear,        3),
        "sMAPE_DNN":    round(smape_dnn,       3),
        "sMAPE_LEAR":   round(smape_lear,      3),
        "DM_pval_multi": round(dm_pval_multi,  4),
        "DM_sig_hours": sig_hours,
    }


def main():
    print("\n" + "=" * 74)
    print("  epftoolbox — Evaluation Demo (pre-computed forecasts, no training)")
    print("=" * 74)

    rows = []
    for market in MARKETS:
        print(f"\n  Processing market: {market} ...", end=" ", flush=True)
        r = evaluate_market(market)
        rows.append(r)
        print("done")

    # ── MAE table ──────────────────────────────────────────────────────────
    print("\n" + "-" * 50)
    print(f"  {'Market':<6}  {'MAE DNN':>10}  {'MAE LEAR':>10}  {'Winner':>8}")
    print("-" * 50)
    for r in rows:
        winner = "DNN" if r["MAE_DNN"] < r["MAE_LEAR"] else "LEAR"
        print(f"  {r['market']:<6}  {r['MAE_DNN']:>10.3f}  {r['MAE_LEAR']:>10.3f}  {winner:>8}")

    # ── sMAPE table ────────────────────────────────────────────────────────
    print("\n" + "-" * 50)
    print(f"  {'Market':<6}  {'sMAPE DNN':>10}  {'sMAPE LEAR':>10}  {'Winner':>8}")
    print("-" * 50)
    for r in rows:
        winner = "DNN" if r["sMAPE_DNN"] < r["sMAPE_LEAR"] else "LEAR"
        print(f"  {r['market']:<6}  {r['sMAPE_DNN']:>10.3f}  {r['sMAPE_LEAR']:>10.3f}  {winner:>8}")

    # ── Diebold-Mariano table ──────────────────────────────────────────────
    print("\n" + "-" * 68)
    print(f"  {'Market':<6}  {'DM p-val (multi)':>18}  {'Sig? (p<0.05)':>14}  {'Sig hours/24':>13}")
    print("-" * 68)
    for r in rows:
        sig = "YES" if r["DM_pval_multi"] < 0.05 else "no"
        print(f"  {r['market']:<6}  {r['DM_pval_multi']:>18.4f}  {sig:>14}  {r['DM_sig_hours']:>8}/24")

    print("\n  DM test: LEAR Ensemble vs DNN Ensemble (norm=1)")
    print("  Multivariate p-val: joint test across all 24 hours.")
    print("  Sig hours: how many individual hours differ significantly.\n")


if __name__ == "__main__":
    main()
