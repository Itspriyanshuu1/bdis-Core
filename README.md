# BDIS-Core: AI-Driven Business Decision Intelligence System

**BDIS-Core** is an interactive Decision Intelligence Platform for e-commerce and retail revenue management. It unifies descriptive diagnostics, price elasticity modeling, constrained mathematical optimization, Monte Carlo risk simulation, and a grounded executive AI copilot inside a Streamlit workspace.

![BDIS-Core Architecture](implementation_architecture_diagram.png)

---

## Key Capabilities

1. **Automated Root-Cause Diagnostics** — Surfaces top profit drivers, high-elasticity volume bottlenecks, and untapped pricing power at the SKU level.
2. **Demand & Price Elasticity Modeling** — Estimates SKU-level price sensitivity using Log-Log demand elasticity (`src/elasticity_model.py`).
3. **Prescriptive Pricing Optimization** — Uses Linear/Integer Programming via **PuLP** (`src/prescriptive_engine.py`) with an interactive **Margin vs. Volume** policy slider to maximize net profit under operational constraints.
4. **90-Day Revenue Trajectory Forecast** — Compares baseline vs. AI-prescribed forward revenue with seasonal weekend demand modeling.
5. **Monte Carlo Risk Simulator** — Stress-tests pricing recommendations across 1,000 randomized market shock trials to quantify **95% Value-at-Risk (VaR)** and strategy win rate (`src/risk_simulator.py`).
6. **BDIS Decision Copilot & Supplier Dispatcher** — Grounded Q&A advisor (works out of the box with built-in analytical NLP or an optional Gemini API key) plus one-click supplier negotiation email drafting (`src/ai_copilot.py`).
7. **Multi-Catalog & Custom CSV Upload** — Ships with ready-to-run Electronics, Fashion, and Home & Kitchen retail catalogs, supports arbitrary CSV uploads, and formats outputs across `₹`, `$`, `€`, and `£`.

---

## Tech Stack

- **UI & Visualization:** Streamlit, Plotly, Matplotlib
- **Data & ML:** Pandas, NumPy, Scikit-learn, SciPy
- **Optimization:** PuLP (Linear / Integer Programming)
- **AI Copilot:** Google Gemini API (optional) with built-in deterministic analytical NLP fallback

---

## Project Structure

```text
bdis-core/
├── app.py                                   # Streamlit executive dashboard & copilot UI
├── implementation_architecture_diagram.png  # System architecture diagram
├── requirements.txt                         # Python dependencies
├── run_app.bat                              # Windows quick-launch script
├── data/
│   ├── processed/
│   │   └── enterprise_retail_transactions.csv
│   ├── sample_customer_upload.csv
│   ├── test_electronics_catalog.csv
│   ├── test_fashion_retail.csv
│   └── test_home_appliances.csv
└── src/
    ├── __init__.py
    ├── data_loader.py                       # CSV ingestion, schema mapping & catalog prep
    ├── elasticity_model.py                  # Log-Log demand elasticity estimation
    ├── prescriptive_engine.py               # PuLP constrained pricing optimizer
    ├── risk_simulator.py                    # 1,000-trial Monte Carlo VaR stress tester
    └── ai_copilot.py                        # Grounded executive copilot & email drafter
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Itspriyanshuu1/bdis-Core.git
cd bdis-Core
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```
On Windows, you can also double-click `run_app.bat`.

*(Optional)* Enter a **Gemini API Key** in the sidebar (or set `GEMINI_API_KEY`) to enable LLM-powered executive responses; otherwise, the built-in analytical NLP engine works offline with zero configuration.
