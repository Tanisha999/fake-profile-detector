# Fake Instagram Profile Detector

A small web app that estimates whether an Instagram profile is fake from details
anyone can see on it. It returns a score and the details that influenced it most.

## Run it

Tested with Python 3.10 on Windows.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python server_2/server_1.py
```

Open http://127.0.0.1:5000. On macOS or Linux, activate with `source .venv/bin/activate`.

Retrain the model with `python model_2/train.py`. Run the tests with `python -m pytest`.

## Results

Cross-validation on the training data (5 folds, repeated 5 times):

| Model | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| **Logistic regression (selected)** | 93.4% | 95.1% | 91.6% | 0.983 |
| Random forest | 92.1% | 93.1% | 91.0% | 0.981 |
| Gradient boosting | 92.2% | 92.6% | 91.8% | 0.977 |
| Random forest, first version's 6 features | 91.2% | 91.4% | 91.2% | 0.967 |

The model with the best cross-validated ROC AUC was selected. The top three are
close, so the choice also favours the simplest model.

The selected model on the separate test set of 120 profiles: **90.0% accuracy,
87.5% precision, 93.3% recall, 0.978 ROC AUC**.

| | Predicted genuine | Predicted fake |
|---|---|---|
| **Genuine** | 52 | 8 |
| **Fake** | 4 | 56 |

Full numbers are in `model_2/metrics.json`.

## How it works

- `model_2/features.py` turns a profile into 11 numbers, such as the share of digits
  in the username. The server uses the dataset's feature definitions.
- `model_2/train.py` compares the models, saves the best one and writes the metrics.
- `server_2/server_1.py` checks the input, makes the prediction and serves the page.
- `client_2/` is the web page.

To explain a prediction, the server replaces one feature at a time with values from
100 training profiles. The features that move the score most are shown.

## API

`POST /predict`

```json
{
  "username": "user83920174", "full_name": "", "bio": "",
  "has_profile_pic": false, "has_external_url": false, "is_private": false,
  "posts": 0, "followers": 12, "follows": 900
}
```

The response has `prediction` (`fake` or `genuine`), `fake_score` (0 to 1) and
`reasons`. Invalid input returns status 400 with a message for each field.

## Limits

- The dataset is small: 576 training rows (574 without duplicates) and 120 test rows.
- Half the profiles in it are fake. Real-world fakes are rarer, so more of the
  flagged accounts would be genuine than the precision above suggests.
- 8 of 60 genuine test profiles were wrongly flagged. Do not use the result as the
  only reason to act against someone.
- Fake accounts change over time, and the model has not been tested on recent ones.
- `python server_2/server_1.py` starts Flask's development server. Use a production
  WSGI server to deploy it.

## Credits

This is a rebuilt version of [minor_project](https://github.com/shalupatidar22/minor_project)
by shalupatidar22.

## Data

[Instagram fake spammer genuine accounts](https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts)
by Bardiya Bakhshandeh on Kaggle, licensed under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The CSV files in `model_2/data` are
unmodified copies, downloaded from a GitHub mirror.
