# Customer Churn Lab

Select a churn threshold using an explicit cost for missed positives.

## Quick start

Use Python 3.12 from the repository root. A virtual environment is recommended.

```sh
python -m pip install -r requirements.txt
python app.py
python -m unittest -v
```

Additional example (see prerequisites below):

```sh
python app.py --csv customers.csv
```

## How it works

Use a 60/20/20 ordered split. Fit regularized logistic regression on the first segment. Minimize FP + 4 FN on validation. Report test confusion counts against two baselines.

See [app.py](app.py) for `evaluate` and [test_app.py](test_app.py) for the 3 tests.

## Reference run

Synthetic test cost 149 at 0.32 versus 179 at 0.5.

## Scope

Simulated costs and labels. For real CSV use months,tickets,bill,churn in chronological order, one independent observation per customer.
