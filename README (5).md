# Final Data Science Capstone Project

## Project overview
This capstone demonstrates an end-to-end data science workflow using a synthetic retail
sales dataset. It combines data preparation, exploratory analysis, business reporting,
visualization, and a baseline machine-learning classification model.

## Objectives
- Inspect and validate raw structured data.
- Clean records and engineer useful analytical features.
- Calculate business KPIs and compare sales segments.
- Visualize category, region, channel, and monthly sales patterns.
- Train and evaluate a baseline model that classifies orders as higher-value or lower-value.

## Dataset
`data/capstone_sales_data.csv` is synthetic practice data generated for this project.
It contains 300 order records with dates, regions, sales channels, products, categories,
quantities, unit prices, and discount percentages. It contains no real customer information.

## Repository structure
```text
Final_Data_Science_Capstone_Project/
├── data/
│   └── capstone_sales_data.csv
├── notebooks/
│   └── final_data_science_capstone.ipynb
├── src/
│   └── capstone_analysis.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup
Use Python 3.10 or later.

```bash
python -m venv .venv
```

Activate the environment:
- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the capstone
Run the notebook:

```bash
jupyter notebook
```

Open `notebooks/final_data_science_capstone.ipynb` and run all cells in order.

Or run the script:

```bash
python src/capstone_analysis.py
```

The script prints KPI summaries and classification metrics and saves charts under `outputs/`.

## Methodology
1. Data inspection and quality checks.
2. Cleaning and feature engineering, including net sales and order month.
3. Exploratory data analysis and KPI reporting.
4. Visualization of sales segments and monthly trends.
5. Median-based high-value order labeling.
6. Train/test split and preprocessing with a scikit-learn pipeline.
7. Random Forest classification and evaluation using accuracy, precision, recall,
   F1-score, and a confusion matrix.

## Important limitations
The data is synthetic and the model is a learning baseline, not a production system.
The high-value label is defined from the dataset's median net sales. Results should not
be interpreted as real business forecasts or causal findings. For a real deployment,
use an appropriate real-world dataset, validate the target definition, compare models,
and evaluate potential bias and data leakage.
