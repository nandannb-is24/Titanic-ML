# Titanic Survival Prediction 🚢

This project predicts whether a passenger survived the Titanic disaster using machine learning.

## 📊 Problem

Given passenger data (age, sex, class, etc.), predict survival.

## ⚙️ Tech Stack

* Python
* Pandas
* Scikit-learn

## 🤖 Model

* Logistic Regression

## 🧹 Data Processing

* Handled missing values (Age, Fare, Embarked)
* Encoded categorical variables (Sex, Embarked)
* Dropped irrelevant columns (Name, Ticket, Cabin)

## 📈 Accuracy

~75–80% on validation data

## ▶️ How to Run

```bash
pip install -r requirements.txt
python titanic_predictor.py
```

## 📁 Files

* `titanic_predictor.py` → main script
* `train.csv` → training data
* `test.csv` → test data
* `submission.csv` → predictions

## 🚀 Future Improvements

* Feature engineering
* Random Forest / XGBoost
* Cross-validation

---

Made as a beginner ML project 💡
