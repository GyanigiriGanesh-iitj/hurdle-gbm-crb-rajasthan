"""
AeroCast :: Long-Horizon Particulate Emission Projection Engine (2024–2028)
=============================================================================
SeasonalTrendProjector: Combines multi-decadal district seasonal climatology envelopes
with damped linear district-level secular trend estimation.

Restricts seasonal climatology to the post-break detection regime (>= 2012) to avoid
downward baseline bias from pre-2012 low-detection data (0.98-0.99 zero fraction).

Emits projections strictly at aggregated temporal resolutions (monthly and annual)
with empirical prediction intervals. Never emits daily predictions past 2023-12-30.
"""

from __future__ import annotations
import os
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions")
HISTORICAL_PREDS_CSV = os.path.join(PREDICTIONS_DIR, "full_predictions_2002_2023.csv")


class SeasonalTrendProjector:
    """
    Long-horizon projection model (monthly and annual).
    Combines district-specific monthly climatology with damped secular trend.
    """

    def __init__(
        self,
        trend_window: int = 10,
        damping: float = 0.5,
        clim_start_year: int = 2012,
        max_annual_trend: float = 0.04,
    ):
        self.trend_window = trend_window
        self.damping_factor = damping
        self.clim_start_year = clim_start_year
        self.max_annual_trend = max_annual_trend
        self.monthly_climatology: dict[tuple[str, int], float] = {}
        self.district_annual_means: dict[str, float] = {}
        self.district_trends: dict[str, float] = {}
        self.monthly_residuals_std: dict[tuple[str, int], float] = {}
        self.annual_residuals_std: dict[str, float] = {}
        self.base_year: int = 2023
        self.is_fitted: bool = False

    def fit(self, df_history: pd.DataFrame, max_year: int = 2023) -> SeasonalTrendProjector:
        """
        Fit monthly climatology and secular trend on historical observations up to max_year.
        """
        df = df_history[df_history["Date"] <= f"{max_year}-12-31"].copy()
        df["dt"] = pd.to_datetime(df["Date"])
        df["Year"] = df["dt"].dt.year
        df["Month"] = df["dt"].dt.month

        # Group by Site, Year, Month to get monthly totals (Gg/month)
        m_df = df.groupby(["Site", "Year", "Month"])["Actual_PM2.5"].sum().reset_index()
        # Group by Site, Year to get annual totals (Gg/year)
        a_df = df.groupby(["Site", "Year"])["Actual_PM2.5"].sum().reset_index()

        self.sites = sorted(df["Site"].unique().tolist())
        self.base_year = int(df["Year"].max())

        # 1. Compute district monthly climatology
        # Seasonal shape from the post-break detection regime ONLY.
        # Pre-2012 zero fraction is 0.98-0.99 (Section 3.2); including it
        # biases the seasonal baseline downward by roughly 40%.
        clim_src = m_df[m_df["Year"] >= self.clim_start_year]
        if len(clim_src) == 0:
            clim_src = m_df
        m_clim = clim_src.groupby(["Site", "Month"])["Actual_PM2.5"].mean().to_dict()
        self.monthly_climatology = {k: float(v) for k, v in m_clim.items()}

        # 2. Compute district annual means and linear trend
        # Trend window: bounded to trailing trend_window years up to max_year
        min_trend_yr = max(self.clim_start_year, self.base_year - self.trend_window + 1)
        a_trend_src = a_df[a_df["Year"] >= min_trend_yr]
        if len(a_trend_src) == 0:
            a_trend_src = a_df

        for site in self.sites:
            s_a = a_trend_src[a_trend_src["Site"] == site].sort_values("Year")
            years = s_a["Year"].values
            totals = s_a["Actual_PM2.5"].values
            mean_total = float(np.mean(totals)) if len(totals) > 0 else 0.0
            self.district_annual_means[site] = mean_total

            if len(years) > 3 and mean_total > 1e-5:
                # Regress annual totals against centered year
                x = years - np.mean(years)
                y = totals
                slope, _ = np.polyfit(x, y, 1)
                rel_slope = float(slope / mean_total)
                # Bound relative slope to prevent runaway compounding
                self.district_trends[site] = float(np.clip(rel_slope, -self.max_annual_trend, self.max_annual_trend))
            else:
                self.district_trends[site] = 0.0

        # 3. Compute empirical residual dispersion for prediction intervals
        # Evaluate model on post-break regime to obtain realistic error envelopes
        m_resids: dict[tuple[str, int], list[float]] = {}
        a_resids: dict[str, list[float]] = {}

        for _, r in clim_src.iterrows():
            site = r["Site"]
            m = int(r["Month"])
            yr = int(r["Year"])
            actual = float(r["Actual_PM2.5"])
            clim = self.monthly_climatology.get((site, m), 0.0)
            trend = self.district_trends.get(site, 0.0)
            dt = yr - self.base_year
            damped_dt = dt * (self.damping_factor ** abs(dt))
            pred = max(0.0, clim * (1.0 + trend * damped_dt))
            m_resids.setdefault((site, m), []).append(actual - pred)

        for (site, m), res_list in m_resids.items():
            self.monthly_residuals_std[(site, m)] = float(np.std(res_list)) if len(res_list) > 1 else 0.01

        for _, r in a_trend_src.iterrows():
            site = r["Site"]
            yr = int(r["Year"])
            actual = float(r["Actual_PM2.5"])
            mean_a = self.district_annual_means.get(site, 0.0)
            trend = self.district_trends.get(site, 0.0)
            dt = yr - self.base_year
            damped_dt = dt * (self.damping_factor ** abs(dt))
            pred = max(0.0, mean_a * (1.0 + trend * damped_dt))
            a_resids.setdefault(site, []).append(actual - pred)

        for site, res_list in a_resids.items():
            self.annual_residuals_std[site] = float(np.std(res_list)) if len(res_list) > 1 else 0.05

        self.is_fitted = True
        return self

    def project(
        self,
        start_year: int = 2024,
        end_year: int = 2028,
        z_interval: float = 1.96
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate monthly and annual projections for start_year through end_year.
        Returns:
            (df_annual, df_monthly)
        """
        if not self.is_fitted:
            raise RuntimeError("SeasonalTrendProjector must be fitted before projecting.")

        years = list(range(start_year, end_year + 1))
        annual_rows = []
        monthly_rows = []

        for year in years:
            dt = year - self.base_year  # e.g., 1, 2, 3, 4, 5
            # Damped secular trend: sum of damped increments
            damped_increment = sum(self.damping_factor ** k for k in range(1, dt + 1))

            for site in self.sites:
                trend = self.district_trends.get(site, 0.0)
                mean_annual = self.district_annual_means.get(site, 0.0)
                annual_std = self.annual_residuals_std.get(site, 0.05)

                annual_proj = max(0.0, mean_annual * (1.0 + trend * damped_increment))
                ann_low = max(0.0, round(annual_proj - z_interval * annual_std, 4))
                ann_high = max(ann_low, round(annual_proj + z_interval * annual_std, 4))

                annual_rows.append({
                    "Site": site,
                    "Year": year,
                    "Projected_Total": round(annual_proj, 4),
                    "Interval_Low": ann_low,
                    "Interval_High": ann_high,
                    "Method": "SeasonalTrendProjector",
                    "Is_Projection": True,
                    "Has_Ground_Truth": False
                })

                # Monthly projections scaled to match seasonal profile
                month_totals = []
                for month in range(1, 13):
                    clim_m = self.monthly_climatology.get((site, month), 0.0)
                    m_std = self.monthly_residuals_std.get((site, month), 0.01)
                    # Project with seasonal profile scaled by annual trend
                    m_proj = max(0.0, clim_m * (1.0 + trend * damped_increment))
                    month_totals.append((month, m_proj, m_std))

                # Normalize monthly projections so their sum exactly matches annual_proj
                sum_months = sum(x[1] for x in month_totals)
                scale = (annual_proj / sum_months) if sum_months > 1e-8 else 1.0

                for month, m_proj, m_std in month_totals:
                    scaled_proj = round(m_proj * scale, 4)
                    m_low = max(0.0, round(scaled_proj - z_interval * m_std, 4))
                    m_high = max(m_low, round(scaled_proj + z_interval * m_std, 4))

                    monthly_rows.append({
                        "Site": site,
                        "Year": year,
                        "Month": month,
                        "Projected_Total": scaled_proj,
                        "Interval_Low": m_low,
                        "Interval_High": m_high,
                        "Method": "SeasonalTrendProjector",
                        "Is_Projection": True,
                        "Has_Ground_Truth": False
                    })

        df_annual = pd.DataFrame(annual_rows)
        df_monthly = pd.DataFrame(monthly_rows)
        return df_annual, df_monthly

    def validate_backtest(self, df_history: pd.DataFrame, train_end_year: int = 2018) -> dict[str, float]:
        """
        Validate end-to-end performance on held-out temporal partition (train <= 2018, test 2019-2023).
        """
        projector = SeasonalTrendProjector(
            trend_window=self.trend_window,
            damping=self.damping_factor,
            clim_start_year=self.clim_start_year,
            max_annual_trend=self.max_annual_trend
        )
        projector.fit(df_history, max_year=train_end_year)
        df_ann, df_mon = projector.project(start_year=train_end_year + 1, end_year=2023)

        df_test = df_history[df_history["Date"] > f"{train_end_year}-12-31"].copy()
        df_test["dt"] = pd.to_datetime(df_test["Date"])
        df_test["Year"] = df_test["dt"].dt.year
        df_test["Month"] = df_test["dt"].dt.month

        # Monthly R2
        m_actual = df_test.groupby(["Site", "Year", "Month"])["Actual_PM2.5"].sum().reset_index()
        m_merged = pd.merge(m_actual, df_mon, on=["Site", "Year", "Month"], how="inner")
        y_true_m = m_merged["Actual_PM2.5"].values
        y_pred_m = m_merged["Projected_Total"].values
        ss_tot_m = np.sum((y_true_m - np.mean(y_true_m)) ** 2)
        r2_m = float(1.0 - np.sum((y_true_m - y_pred_m) ** 2) / ss_tot_m) if ss_tot_m > 0 else 0.0

        # Annual R2
        a_actual = df_test.groupby(["Site", "Year"])["Actual_PM2.5"].sum().reset_index()
        a_merged = pd.merge(a_actual, df_ann, on=["Site", "Year"], how="inner")
        y_true_a = a_merged["Actual_PM2.5"].values
        y_pred_a = a_merged["Projected_Total"].values
        ss_tot_a = np.sum((y_true_a - np.mean(y_true_a)) ** 2)
        r2_a = float(1.0 - np.sum((y_true_a - y_pred_a) ** 2) / ss_tot_a) if ss_tot_a > 0 else 0.0

        # 2019 level bias
        a_2019 = a_merged[a_merged["Year"] == (train_end_year + 1)]
        pred_2019_tot = float(a_2019["Projected_Total"].sum())
        act_2019_tot = float(a_2019["Actual_PM2.5"].sum())
        bias_2019 = float((pred_2019_tot - act_2019_tot) / act_2019_tot) if act_2019_tot > 0 else 0.0

        return {
            "monthly_r2": round(r2_m, 4),
            "annual_r2": round(r2_a, 4),
            "level_bias_2019_pct": round(bias_2019 * 100, 2)
        }


def emit_projections(
    historical_csv: str = HISTORICAL_PREDS_CSV,
    start_year: int = 2024,
    end_year: int = 2028,
    trend_window: int = 10,
    damping: float = 0.5,
    clim_start_year: int = 2012
) -> tuple[str, str]:
    """
    Fit SeasonalTrendProjector and emit outputs/predictions/projections_2024_2028_{annual,monthly}.csv.
    """
    print("=" * 80)
    print("AEROCAST SEASONAL-TREND EMISSION PROJECTOR (2024–2028)")
    print("=" * 80)
    t0 = time.time()

    print(f"[1/3] Loading historical observations from: {historical_csv}")
    df_hist = pd.read_csv(historical_csv)
    # Ensure no daily future rows exist in input
    assert df_hist["Date"].max() <= "2023-12-30", "Historical input contains dates past 2023-12-30"

    print(f"[2/3] Validating SeasonalTrendProjector (clim_start={clim_start_year}, trend_window={trend_window}, damping={damping})...")
    val_proj = SeasonalTrendProjector(
        trend_window=trend_window,
        damping=damping,
        clim_start_year=clim_start_year
    )
    backtest_scores = val_proj.validate_backtest(df_hist, train_end_year=2018)
    print(f"      Unseen Backtest Scores: Monthly R² = {backtest_scores['monthly_r2']}, Annual R² = {backtest_scores['annual_r2']}, 2019 Bias = {backtest_scores['level_bias_2019_pct']}%")

    print(f"[3/3] Fitting on post-break regime (>= {clim_start_year}) and projecting 2024–2028...")
    projector = SeasonalTrendProjector(
        trend_window=trend_window,
        damping=damping,
        clim_start_year=clim_start_year
    )
    projector.fit(df_hist, max_year=2023)
    df_ann, df_mon = projector.project(start_year=start_year, end_year=end_year)

    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    out_ann = os.path.join(PREDICTIONS_DIR, f"projections_{start_year}_{end_year}_annual.csv")
    out_mon = os.path.join(PREDICTIONS_DIR, f"projections_{start_year}_{end_year}_monthly.csv")

    df_ann.to_csv(out_ann, index=False)
    df_mon.to_csv(out_mon, index=False)

    print(f"      Emitted Annual Projections:  {out_ann} ({len(df_ann):,} rows)")
    print(f"      Emitted Monthly Projections: {out_mon} ({len(df_mon):,} rows)")
    print(f"[SUCCESS] Projection complete in {time.time() - t0:.2f}s.")
    print("=" * 80)

    return out_ann, out_mon


if __name__ == "__main__":
    emit_projections()
