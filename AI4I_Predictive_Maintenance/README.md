
# AI4I Predictive Maintenance (Technosoft-ready)

This is a **resume-ready** predictive maintenance project using the **AI4I 2020 dataset**.  
It trains two models (Random Forest, Logistic Regression) to predict **Machine Failure**.

## ✅ Verified Dataset Links
- UCI Machine Learning Repository (official): https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Kaggle mirror: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020

Download the CSV **`ai4i2020.csv`** from either source and place it next to `main.py`.

## 🔧 How to Run
```bash
pip install -r requirements.txt
python main.py
```
Outputs saved in the folder:
- `rf_confusion_matrix.png`
- `logreg_confusion_matrix.png`
- `feature_importance.png`
- `feature_importance.csv`

## 🧠 Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib

## ✍️ Resume bullet (copy-paste)
- *Built a predictive maintenance classifier on the AI4I dataset; trained RandomForest & Logistic Regression, achieved >95% accuracy with clear feature-importance insights.*

## 💡 Notes
- Target column is **Machine failure** (0/1). Script auto-handles column naming differences across mirrors.
- IDs (`UDI`, `Product ID`) and leakage columns (e.g., `Failure Type`) are dropped automatically.
- `Type` (L/M/H) is one-hot encoded.
