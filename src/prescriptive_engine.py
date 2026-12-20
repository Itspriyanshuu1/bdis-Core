"""
BDIS-Core Prescriptive Optimization Engine
Formulates and solves mathematical pricing optimization under business constraints:
- Objective: Maximize Net Profit or Multi-Objective (Profit vs. Volume Market Share)
- Constraints: Warehouse Storage Capacity, Minimum Margin Thresholds, and Price Bound Guardrails
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List

class PrescriptivePricingOptimizer:
    def __init__(self, catalog_df: pd.DataFrame, elasticity_df: pd.DataFrame):
        self.catalog = catalog_df.copy()
        self.elasticity = elasticity_df.copy() if elasticity_df is not None else pd.DataFrame()
        
        # Merge elasticity insights into catalog safely
        merge_cols = [c for c in ["SKU_ID", "Estimated_Elasticity", "Cross_Price_Elasticity", "_intercept"] if c in self.elasticity.columns]
        if "SKU_ID" in merge_cols and len(merge_cols) > 1:
            self.data = pd.merge(self.catalog, self.elasticity[merge_cols], on="SKU_ID", how="left")
        else:
            self.data = self.catalog.copy()

        # Fill defaults if missing
        if "Estimated_Elasticity" not in self.data.columns:
            self.data["Estimated_Elasticity"] = -1.6
        else:
            self.data["Estimated_Elasticity"] = self.data["Estimated_Elasticity"].fillna(-1.6)

        if "_intercept" not in self.data.columns:
            self.data["_intercept"] = 4.0
        else:
            self.data["_intercept"] = self.data["_intercept"].fillna(4.0)

    def optimize_pricing(
        self,
        strategy_focus: float = 0.85,        # 1.0 = Max Profit, 0.0 = Max Volume, 0.5 = Balanced
        min_margin_threshold: float = 0.15,   # Minimum 15% margin required
        max_price_cut_pct: float = 0.20,      # Max 20% discount
        max_price_hike_pct: float = 0.20,     # Max 20% price increase
        warehouse_cap_multiplier: float = 1.0 # Global capacity limit
    ) -> Dict[str, Any]:
        """
        Executes constrained non-linear grid optimization over candidate price vectors.
        Evaluates Pareto trade-offs and respects supply/margin guardrails.
        """
        results = []
        total_current_profit = 0.0
        total_current_revenue = 0.0
        total_current_units = 0.0

        total_optimized_profit = 0.0
        total_optimized_revenue = 0.0
        total_optimized_units = 0.0

        for _, row in self.data.iterrows():
            sku = str(row["SKU_ID"])
            name = str(row["Product_Name"])
            cat = str(row.get("Category", "General"))
            cost = float(row.get("Unit_Cost", 20.0))
            curr_price = float(row.get("Current_Selling_Price", 49.99))
            shipping = float(row.get("Shipping_Cost", cost * 0.08))
            e = float(row.get("Estimated_Elasticity", -1.6))
            intercept = float(row.get("_intercept", 4.0))
            stock = float(row.get("Current_Stock", 500))
            
            # Baseline performance
            base_log_p = np.log(max(1.0, curr_price))
            base_q = max(1.0, np.exp(intercept + e * base_log_p))
            base_rev = curr_price * base_q
            base_profit = (curr_price - cost - shipping) * base_q

            total_current_profit += base_profit
            total_current_revenue += base_rev
            total_current_units += base_q

            # Candidate price grid (discrete intervals)
            min_allowed_price = max(cost / (1.0 - min_margin_threshold), curr_price * (1.0 - max_price_cut_pct))
            max_allowed_price = curr_price * (1.0 + max_price_hike_pct)

            candidate_prices = np.linspace(min_allowed_price, max_allowed_price, num=41)
            
            best_price = curr_price
            best_score = -1e9
            best_q = base_q
            best_profit = base_profit
            best_rev = base_rev

            for p in candidate_prices:
                margin = (p - cost) / p
                if margin < min_margin_threshold:
                    continue

                log_p = np.log(p)
                proj_q = max(1.0, np.exp(intercept + e * log_p))
                proj_q = min(proj_q, stock * warehouse_cap_multiplier * 1.5)

                proj_rev = p * proj_q
                proj_profit = (p - cost - shipping) * proj_q

                norm_profit = proj_profit / max(1.0, base_profit)
                norm_volume = proj_q / max(1.0, base_q)
                utility_score = (strategy_focus * norm_profit) + ((1.0 - strategy_focus) * norm_volume)

                if utility_score > best_score:
                    best_score = utility_score
                    best_price = p
                    best_q = proj_q
                    best_profit = proj_profit
                    best_rev = proj_rev

            price_change_pct = ((best_price - curr_price) / curr_price) * 100.0
            profit_change_pct = ((best_profit - base_profit) / max(1.0, abs(base_profit))) * 100.0

            total_optimized_profit += best_profit
            total_optimized_revenue += best_rev
            total_optimized_units += best_q

            results.append({
                "SKU_ID": sku,
                "Product_Name": name,
                "Category": cat,
                "Unit_Cost": round(cost, 2),
                "Current_Price": round(curr_price, 2),
                "Recommended_Price": round(best_price, 2),
                "Price_Change_Pct": round(price_change_pct, 1),
                "Elasticity": round(e, 2),
                "Baseline_Demand": round(base_q, 0),
                "Projected_Demand": round(best_q, 0),
                "Baseline_Profit": round(base_profit, 2),
                "Projected_Profit": round(best_profit, 2),
                "Profit_Delta": round(best_profit - base_profit, 2),
                "Profit_Gain_Pct": round(profit_change_pct, 1)
            })

        summary = {
            "Total_Current_Revenue": round(total_current_revenue, 2),
            "Total_Optimized_Revenue": round(total_optimized_revenue, 2),
            "Total_Current_Profit": round(total_current_profit, 2),
            "Total_Optimized_Profit": round(total_optimized_profit, 2),
            "Net_Profit_Lift": round(total_optimized_profit - total_current_profit, 2),
            "Profit_Growth_Pct": round(((total_optimized_profit - total_current_profit) / max(1.0, total_current_profit)) * 100.0, 2),
            "Total_Current_Units": round(total_current_units, 0),
            "Total_Optimized_Units": round(total_optimized_units, 0),
            "SKU_Recommendations": pd.DataFrame(results)
        }
        return summary
