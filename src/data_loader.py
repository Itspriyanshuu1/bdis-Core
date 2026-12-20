"""
BDIS-Core Data Loader & Enterprise Dataset Generator
Handles robust CSV parsing, fuzzy column auto-detection, cleaning, and enterprise data synthesis.
"""

import os
import re
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

def fuzzy_find_column(df_columns, candidates):
    """Case-insensitive fuzzy matcher for column names."""
    cols_clean = {re.sub(r'[^a-z0-9]', '', str(c).lower()): c for c in df_columns}
    for cand in candidates:
        cand_clean = re.sub(r'[^a-z0-9]', '', cand.lower())
        if cand_clean in cols_clean:
            return cols_clean[cand_clean]
        for col_clean, original in cols_clean.items():
            if cand_clean in col_clean or col_clean in cand_clean:
                return original
    return None

def clean_to_numpy_numeric(series: pd.Series, fallback_array: np.ndarray = None, default_scalar: float = 1.0) -> np.ndarray:
    """
    Extracts a clean 1D float numpy array from any dirty string/numeric series,
    stripping symbols ($ , % units) and filling NaNs with fallback_array or default_scalar.
    """
    if series is None:
        return fallback_array if fallback_array is not None else np.array([])
    
    # Strip everything except digits, minus, and dot
    clean_str = series.astype(str).str.replace(r'[^0-9.-]', '', regex=True)
    numeric = pd.to_numeric(clean_str, errors='coerce').to_numpy(dtype=float)
    
    # Handle NaNs using numpy
    if fallback_array is not None:
        numeric = np.where(np.isnan(numeric), fallback_array, numeric)
    numeric = np.where(np.isnan(numeric), default_scalar, numeric)
    return numeric

def robust_load_csv(uploaded_file) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Reads CSV with multiple encoding fallbacks, strips duplicate index issues,
    and maps columns automatically without any index alignment exceptions.
    """
    encodings = ["utf-8", "latin1", "iso-8859-1", "cp1252"]
    df = None
    for enc in encodings:
        try:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding=enc, sep=None, engine='python')
            if df is not None and not df.empty:
                break
        except Exception:
            continue
            
    if df is None or df.empty:
        raise ValueError("The uploaded CSV is empty or cannot be decoded. Please upload a valid CSV file.")

    # Drop fully empty rows and completely reset index to avoid any pandas index conflicts
    df = df.dropna(how='all').reset_index(drop=True)
    n_rows = len(df)
    cols = list(df.columns)
    
    # Fuzzy detect standard columns
    prod_col = fuzzy_find_column(cols, ["productname", "product", "itemname", "item", "description", "title", "sku", "name"])
    date_col = fuzzy_find_column(cols, ["date", "orderdate", "transactiondate", "invoicedate", "time", "day"])
    price_col = fuzzy_find_column(cols, ["sellingprice", "price", "unitprice", "rate", "amount", "salesprice"])
    qty_col = fuzzy_find_column(cols, ["unitssold", "quantity", "qty", "units", "volume", "sales", "count", "orders"])
    cost_col = fuzzy_find_column(cols, ["unitcost", "cost", "cogs", "purchaseprice", "buyprice"])
    cat_col = fuzzy_find_column(cols, ["category", "department", "dept", "type", "segment", "class"])
    comp_col = fuzzy_find_column(cols, ["competitorprice", "compprice", "competitor", "marketprice"])

    mapping = {
        "Product": prod_col or "Auto-Generated",
        "Date": date_col or "Auto-Generated",
        "Price": price_col or "Default ($49.99)",
        "Quantity": qty_col or "Default (10-50)",
        "Cost": cost_col or "Estimated (62% of Price)",
        "Category": cat_col or "General Retail",
        "Competitor": comp_col or "Estimated (+/- 5%)"
    }

    # Extract clean raw numpy arrays (strictly avoiding pandas index conflict)
    if prod_col and prod_col in df.columns:
        prod_names = df[prod_col].fillna("Unknown Item").astype(str).to_numpy()
        sku_codes = pd.Series(prod_names).astype('category').cat.codes.astype(str).to_numpy()
        sku_ids = np.array([f"SKU-{c}" for c in sku_codes])
    else:
        prod_names = np.array([f"Product {i+1}" for i in range(n_rows)])
        sku_ids = np.array([f"SKU-{100+i}" for i in range(n_rows)])

    if date_col and date_col in df.columns:
        try:
            parsed_dates = pd.to_datetime(df[date_col], errors='coerce')
            parsed_dates = parsed_dates.fillna(pd.to_datetime("2025-01-01")).to_numpy()
        except Exception:
            parsed_dates = pd.date_range("2025-01-01", periods=n_rows, freq='D').to_numpy()
    else:
        parsed_dates = pd.date_range("2025-01-01", periods=n_rows, freq='D').to_numpy()

    if price_col and price_col in df.columns:
        selling_prices = np.clip(clean_to_numpy_numeric(df[price_col], default_scalar=25.0), 0.5, None)
    else:
        selling_prices = np.full(n_rows, 49.99)

    if qty_col and qty_col in df.columns:
        units_sold = np.clip(clean_to_numpy_numeric(df[qty_col], default_scalar=1.0), 1.0, None)
    else:
        np.random.seed(42)
        units_sold = np.random.randint(5, 50, size=n_rows).astype(float)

    if cat_col and cat_col in df.columns:
        categories = df[cat_col].fillna("General Retail").astype(str).to_numpy()
    else:
        categories = np.full(n_rows, "General Retail")

    # Estimated costs using numpy calculations
    default_costs = np.round(selling_prices * 0.62, 2)
    if cost_col and cost_col in df.columns:
        unit_costs = np.clip(clean_to_numpy_numeric(df[cost_col], fallback_array=default_costs, default_scalar=15.0), 0.1, None)
    else:
        unit_costs = default_costs

    if comp_col and comp_col in df.columns:
        comp_prices = np.clip(clean_to_numpy_numeric(df[comp_col], fallback_array=selling_prices, default_scalar=25.0), 0.5, None)
    else:
        np.random.seed(42)
        noise = np.random.uniform(-0.06, 0.06, size=n_rows)
        comp_prices = np.round(selling_prices * (1.0 + noise), 2)

    # Derived Financial Metrics
    shipping_costs = np.round(unit_costs * 0.08, 2)
    holding_costs = np.round(unit_costs * 0.015, 2)
    revenues = np.round(selling_prices * units_sold, 2)
    cogs = np.round(unit_costs * units_sold, 2)
    gross_profits = np.round(revenues - cogs - (units_sold * shipping_costs), 2)
    profit_margins = np.round(np.where(revenues > 0, gross_profits / revenues, 0.0), 4)

    # Assemble clean, standardized DataFrame
    std_df = pd.DataFrame({
        "Date": parsed_dates,
        "SKU_ID": sku_ids,
        "Product_Name": prod_names,
        "Category": categories,
        "Unit_Cost": unit_costs,
        "Selling_Price": selling_prices,
        "Competitor_Price": comp_prices,
        "Units_Sold": units_sold,
        "Stock_Level": np.full(n_rows, 800),
        "Warehouse_Capacity": np.full(n_rows, 1500),
        "Shipping_Cost": shipping_costs,
        "Holding_Cost": holding_costs,
        "Revenue": revenues,
        "COGS": cogs,
        "Gross_Profit": gross_profits,
        "Profit_Margin": profit_margins,
        "True_Elasticity": np.full(n_rows, -1.6)
    })

    return std_df, mapping

def generate_enterprise_retail_data(num_products: int = 15, days: int = 180, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic multi-category retail dataset with embedded price elasticity,
    seasonality, competitor actions, and inventory constraints.
    """
    np.random.seed(seed)
    
    categories = {
        "Consumer Electronics": {
            "products": ["Ultra HD Smart TV", "Wireless Noise-Cancelling Headphones", "Gaming Laptop Pro", "Smartwatch Elite"],
            "base_cost": [320.0, 85.0, 650.0, 110.0],
            "base_margin": 0.30,
            "true_elasticity": [-1.8, -2.4, -1.5, -2.0]
        },
        "Home & Kitchen Appliances": {
            "products": ["Espresso Coffee Machine", "Smart Air Fryer XL", "Robotic Vacuum Cleaner", "Precision Blender"],
            "base_cost": [95.0, 45.0, 160.0, 35.0],
            "base_margin": 0.35,
            "true_elasticity": [-1.4, -1.9, -1.6, -1.3]
        },
        "Fashion & Apparel": {
            "products": ["Premium Denim Jacket", "Merino Wool Sweater", "All-Weather Trail Boots", "Leather Messenger Bag"],
            "base_cost": [40.0, 32.0, 55.0, 60.0],
            "base_margin": 0.45,
            "true_elasticity": [-2.8, -2.2, -1.9, -2.5]
        },
        "Office & Workspace": {
            "products": ["Ergonomic Mesh Chair", "Motorized Standing Desk", "Mechanical Keyboard"],
            "base_cost": [120.0, 190.0, 45.0],
            "base_margin": 0.32,
            "true_elasticity": [-1.2, -1.3, -1.7]
        }
    }
    
    records = []
    start_date = pd.to_datetime("2025-01-01")
    
    sku_id = 100
    for cat_name, cat_data in categories.items():
        for prod_name, cost, true_e in zip(cat_data["products"], cat_data["base_cost"], cat_data["true_elasticity"]):
            sku_id += 1
            base_price = round(cost / (1 - cat_data["base_margin"]), 2)
            base_daily_demand = np.random.randint(25, 75)
            warehouse_capacity = np.random.randint(600, 1500)
            
            for d in range(days):
                date = start_date + pd.Timedelta(days=d)
                day_of_week = date.dayofweek
                is_weekend = 1 if day_of_week in [5, 6] else 0
                
                price_noise = np.random.uniform(-0.12, 0.12)
                current_price = round(base_price * (1 + price_noise), 2)
                
                comp_noise = np.random.uniform(-0.10, 0.10)
                competitor_price = round(base_price * (1 + comp_noise), 2)
                
                weekend_boost = 1.25 if is_weekend else 1.0
                holiday_boost = 1.4 if (date.month in [11, 12] or (date.month == 2 and date.day == 14)) else 1.0
                
                price_ratio = current_price / base_price
                comp_ratio = competitor_price / current_price
                comp_sensitivity = 0.5
                
                log_q = (
                    np.log(base_daily_demand)
                    + true_e * np.log(price_ratio)
                    + comp_sensitivity * np.log(comp_ratio)
                    + np.random.normal(0, 0.12)
                )
                
                units_demanded = max(1, int(np.exp(log_q) * weekend_boost * holiday_boost))
                inventory_on_hand = max(0, warehouse_capacity - int(units_demanded * np.random.uniform(0.7, 1.2)))
                units_sold = min(units_demanded, warehouse_capacity)
                
                shipping_cost = round(cost * 0.08, 2)
                holding_cost_per_unit = round(cost * 0.015, 2)
                
                revenue = round(units_sold * current_price, 2)
                cogs = round(units_sold * cost, 2)
                gross_profit = round(revenue - cogs - (units_sold * shipping_cost), 2)
                profit_margin = round((gross_profit / revenue) if revenue > 0 else 0, 4)
                
                records.append({
                    "Date": date,
                    "SKU_ID": f"SKU-{sku_id}",
                    "Product_Name": prod_name,
                    "Category": cat_name,
                    "Unit_Cost": cost,
                    "Selling_Price": current_price,
                    "Competitor_Price": competitor_price,
                    "Units_Sold": units_sold,
                    "Stock_Level": inventory_on_hand,
                    "Warehouse_Capacity": warehouse_capacity,
                    "Shipping_Cost": shipping_cost,
                    "Holding_Cost": holding_cost_per_unit,
                    "Revenue": revenue,
                    "COGS": cogs,
                    "Gross_Profit": gross_profit,
                    "Profit_Margin": profit_margin,
                    "True_Elasticity": true_e
                })
                
    df = pd.DataFrame(records)
    return df

def get_product_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates historical transactions into current catalog view."""
    for col in ["Selling_Price", "Units_Sold", "Revenue", "Gross_Profit", "Stock_Level", "Warehouse_Capacity", "Shipping_Cost", "Holding_Cost", "Unit_Cost"]:
        if col not in df.columns:
            if col == "Unit_Cost":
                df[col] = df["Selling_Price"] * 0.60
            elif col == "Shipping_Cost":
                df[col] = df["Unit_Cost"] * 0.08
            elif col == "Holding_Cost":
                df[col] = df["Unit_Cost"] * 0.015
            elif col == "Stock_Level":
                df[col] = 800
            elif col == "Warehouse_Capacity":
                df[col] = 1500
            elif col == "Revenue":
                df[col] = df["Selling_Price"] * df["Units_Sold"]
            elif col == "Gross_Profit":
                df[col] = df["Revenue"] * 0.35

    if "Competitor_Price" not in df.columns:
        df["Competitor_Price"] = df["Selling_Price"]

    catalog = df.groupby(["SKU_ID", "Product_Name", "Category"]).agg(
        Avg_Selling_Price=("Selling_Price", "mean"),
        Current_Selling_Price=("Selling_Price", "last"),
        Unit_Cost=("Unit_Cost", "mean"),
        Avg_Competitor_Price=("Competitor_Price", "mean"),
        Total_Units_Sold=("Units_Sold", "sum"),
        Total_Revenue=("Revenue", "sum"),
        Total_Gross_Profit=("Gross_Profit", "sum"),
        Current_Stock=("Stock_Level", "last"),
        Warehouse_Capacity=("Warehouse_Capacity", "first"),
        Shipping_Cost=("Shipping_Cost", "first"),
        Holding_Cost=("Holding_Cost", "first")
    ).reset_index()
    
    catalog["Historical_Margin"] = (catalog["Total_Gross_Profit"] / catalog["Total_Revenue"].replace(0, 1)).round(4)
    return catalog
