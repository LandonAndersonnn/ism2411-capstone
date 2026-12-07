# ISM2411 Capstone — Small-Business Loan Portfolio Analysis

[![Capstone video](https://img.youtube.com/vi/U5Fq7uYlv7E/0.jpg)](https://www.youtube.com/watch?v=U5Fq7uYlv7E)

**Author:** Landon

This project looks at about 5,000 small-business loans from a Florida community bank. It asks which industries default most, whether credit score predicts default, and whether the largest loans carry most of the bank's losses.

## How to run it
1. Install Python 3.10+ and the packages: `pip install pandas matplotlib seaborn`
2. Keep `capstone_finance.csv` in the `data/` folder next to the script.
3. Run `python capstone_landon.py` from VS Code's terminal, or press the Run ▶ button.
4. Output: three charts in `charts/`, the cleaned data in `data/clean_data.csv`, and the report `Landon_Capstone_Report.pdf`. Close each chart window to continue, or set `SHOW_CHARTS = False` at the top of the script.

## Business questions
1. Which industries default most often, and how much money do those defaults cost the bank?
2. Does a borrower's credit score predict default? How much riskier is the lowest credit band than the highest?
3. Are bigger loans riskier? Do the largest loans carry a bigger share of losses than their share of the loan count?

## Files
| File | What it is |
|---|---|
| `capstone_landon.py` | Loads, cleans, analyzes, makes charts and builds the PDF report |
| `data/capstone_finance.csv` | Raw dataset |
| `data/clean_data.csv` | Cleaned dataset (written by the script) |
| `charts/` | One PNG per business question |
| `Landon_Capstone_Report.pdf` | 2-page written report |
