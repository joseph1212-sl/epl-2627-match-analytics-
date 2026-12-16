# epl-2627-match-analytics-
Python data science analysis and match outcome prediction on 2026/27 Premier league stats. 
# ⚽ 2026/27 Premier League Match Performance & Win Predictor

An end-to-end exploratory data analysis (EDA) and machine learning project analyzing match statistics from the first 140 games (14 matchweeks) of the 2026/27 English Premier League season.

## 🎯 Project Objectives
- Measure the impact of home advantage on match outcomes and goal scoring.
- Test whether raw shot volume or shot accuracy/conversion rate drives wins.
- Compare club-level attacking efficiency across all 20 Premier League teams.
- Build a baseline machine learning classifier to predict home wins from match statistics.

## 🛠️ Tech Stack & Dataset
- **Language & Libraries:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn
- **Environment:** Google Colab
- **Data Source:** [Football-Data.co.uk](https://www.football-data.co.uk/) (2026/27 Premier League match logs, 140 matches)

## 🔍 Key Findings
1. **Home Advantage Remains Strong:** Home teams won **42.14%** of matches compared to **27.86%** for away teams (with **30.00%** draws).
2. **Quality Beats Volume:** Total shots barely changed between home losses (**14.46**) and home wins (**16.59**), whereas home conversion rate jumped nearly 4x—from **12.72%** in losses to **47.72%** in wins.
3. **Club Efficiency Standouts:** **Manchester City** led total goals scored, **Brentford** posted the highest clinical conversion rate, while **Manchester United** ranked high in shot volume with a low conversion rate.
4. **Match Outcome Prediction:** A `LogisticRegression` model trained on shots, shots on target, and corners achieved **75.00% accuracy** on unseen test matches, confirming that shots on target (`HST` / `AST`) are the strongest predictors of victory.

## 🚀 How to Run
1. Open the `.ipynb` notebook in **Google Colab** or **Jupyter Notebook**.
2. Install dependencies if running locally:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
