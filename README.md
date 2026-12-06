# A/B Test Analysis: Control vs Test Marketing Campaign

**Question:** Does the new (test) campaign get more website visitors to buy than the old (control) campaign?

A company ran two ad campaigns for 30 days in August 2019. For each day we know the money spent, impressions, website clicks, add-to-carts and purchases. This project cleans that data, compares the two campaigns with statistical tests, and gives a clear recommendation.

**Tools:** Python (Pandas, SciPy, statsmodels, Matplotlib), Excel (openpyxl)

---

## How to run it (step by step)

### Step 1: Install Python
Download Python 3.10 or newer from https://www.python.org/downloads/ . On Windows, tick **"Add Python to PATH"**.
Check: open a terminal and type `python --version`. (On Mac/Linux use `python3` everywhere below.)

### Step 2: Open the project folder in a terminal
Unzip `ab-test-analysis.zip`. In VS Code use **File > Open Folder** and then **Terminal > New Terminal**.
Or in File Explorer open the folder, click the address bar, type `cmd` and press Enter.

### Step 3: Create a virtual environment and install packages
```
python -m venv venv
```
Activate it:
- Windows: `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

Then:
```
pip install -r requirements.txt
```

### Step 4: Add the data
The Kaggle **"Marketing A/B Testing"** dataset has two files. You need both:

| File | Where to put it |
|---|---|
| `control_group.csv` | `data/control_group.csv` (already included) |
| `test_group.csv` | `data/test_group.csv` (**you must download this one**) |

Download `test_group.csv` from the same Kaggle page you got the control file from, and save it in the `data/` folder with exactly that name.

Want to try the project first? Use the sample data:
```
python src/generate_sample_data.py
python src/ab_test_analysis.py --sample
```

### Step 5: Run the analysis on the real data
```
python src/ab_test_analysis.py
```
Results print in the terminal and are saved in the `outputs/` folder:

| File | What it is |
|---|---|
| `ab_test_report.xlsx` | Excel report: Summary, Metric Tests, Daily Data, Cleaning Log |
| `purchase_rate_by_group.png` | Average daily purchase rate per campaign, with 95% confidence intervals |
| `daily_purchases.png` | Purchases per day, control vs test |
| `funnel_rates.png` | Click, add-to-cart and purchase rates per campaign |
| `recommendation.txt` | Plain-English recommendation |

### Common problems
- **"File not found ... test_group.csv"**: download the test file and put it in `data/`.
- **"python is not recognized"**: reinstall Python and tick "Add Python to PATH".
- **"No module named ..."**: activate the virtual environment (Step 3) and run `pip install -r requirements.txt` again.

---

## Method

1. **Clean:** remove days with missing values (both files have one empty day, 5 Aug), duplicate dates, and fix the date format.
2. **Create metrics for each day:**
   - Purchases per website click (**primary metric**)
   - Click-through rate (clicks / impressions)
   - Add-to-cart per website click
   - Purchases per day
   - Cost per purchase (spend / purchases)
3. **Hypotheses:** H0: the two campaigns have the same average daily purchase rate. H1: they differ.
4. **Tests:** Welch's t-test (does not assume equal variance) with Mann-Whitney U as a check that does not assume a normal distribution.
5. **Effect size:** difference with a 95% confidence interval, plus Cohen's d.
6. **Power check:** with about 29 days per group, how large a difference could this test detect at 80% power?
7. **Recommendation:** based on the primary metric, with cost per purchase as a secondary note.

Each row is one day, not one visitor, so every day counts as one observation and the tests compare daily averages.

## Results

Run the script on the real data and fill in your findings:

- Control purchase rate (purchases per click): __%
- Test purchase rate: __%
- Difference: __ percentage points (95% CI: __ to __), p = __
- Cost per purchase: control $__ vs test $__
- Recommendation: __

## Project structure
```
ab-test-analysis/
  data/
    control_group.csv    real control data (included)
    test_group.csv       you add this (Kaggle)
    sample/              generated sample files
  src/
    ab_test_analysis.py
    generate_sample_data.py
  outputs/               created when you run the analysis
  requirements.txt
  README.md
```

## Ideas to extend it
- Build a Power BI or Excel dashboard from `ab_test_report.xlsx`.
- Add a bootstrap confidence interval for the purchase rate difference.
- Compare the full funnel (impressions to clicks to cart to purchase) in a Jupyter notebook.
