# Churn & Retention Planner

**Find the customers about to leave, put a dollar value on it, and size the retention campaign that actually pays back.**

Banks lose customers quietly. Offering everyone a retention deal wastes money, and offering it to no one loses revenue. This planner scores 10,000 bank customers for churn risk, explains what drives churn, and finds the campaign size that maximizes net value.

![Overview](docs/overview.png)

## Results

| | |
|---|---|
| Customers analyzed | **10,000** bank customers, **20.4%** of whom left |
| Model accuracy | **0.865 AUC** on customers the model never saw (5-fold cross-validation) |
| Targeting power | Contacting the riskiest **20%** of customers reaches **62%** of all churners |
| Revenue lost to churn | **~$2.0M a year** (at 1% net interest margin + $40 fees per product) |
| Best campaign | Target the riskiest **23%**: **+$256K net**, versus **−$410K** for a blanket offer to everyone |

All dollar figures follow the assumptions in the sidebar, which anyone can change.

## What it does

| Tab | Product question it answers |
|---|---|
| 📊 **Overview** | How big is the churn problem in dollars, and how well can we predict it? |
| 🔍 **Churn drivers** | Why do customers leave? Age, products held, activity and country, plus what the model relies on |
| 💰 **Retention ROI** | How many customers should we target? Net value curve with the best stopping point |
| 🎯 **At-risk customers** | Who exactly, and what should we offer? Ranked list with a next-best action, downloadable as CSV |

![Retention ROI](docs/roi.png)

## Key product insights from the data
* Customers with **2 products churn at 8%** vs **28% with 1 product**: cross-selling a second product is a retention lever.
* **Inactive members churn at 27%** vs 14% for active ones: re-engagement nudges matter.
* Customers with **3–4 products churn at 83–100%**: likely over-sold, so they need a product review, not another offer.
* Customers in **Germany churn at 32%**, double France and Spain.

## How it works
* **Model:** gradient boosting (scikit-learn `HistGradientBoostingClassifier`), out-of-fold scores via 5-fold cross-validation
* **Drivers:** permutation importance (drop in AUC when each feature is shuffled)
* **ROI:** riskiest customers first; revenue saved = churners reached × annual revenue × years retained × save rate; cost = offer cost × customers targeted
* **Responsible AI:** gender is excluded from the model

No API keys, no paid services. Everything runs in the app.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data
Public bank customer churn dataset (10,000 customers in France, Germany and Spain), widely used on Kaggle. Customer surnames were removed.

## Author
**Samarth Yadav**, Product Manager · [LinkedIn](https://www.linkedin.com/in/yadavsamarth98/)
