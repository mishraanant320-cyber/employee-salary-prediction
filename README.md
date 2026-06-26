# Employee Salary Prediction - Quick Start

This project is a Jupyter notebook for predicting income category from the Adult Census dataset.

## 1) Prepare your environment

Open the terminal in this folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Add the dataset

Download the Adult Census dataset and save it as `adult.csv` in this project folder.

The notebook currently reads from `/content/adult.csv`, which is a Google Colab path. For local use, change that line to:

```python
data = pd.read_csv("adult.csv")
```

## 3) Open and run the notebook

Open [employee_salary_prediction (4).ipynb](employee_salary_prediction%20(4).ipynb) in VS Code and run the cells from top to bottom.

## 4) Run the Streamlit app

If you want to launch the web app, run:

```bash
streamlit run app.py
```

## Notes

- The notebook contains an Ngrok auth token. Replace it with your own token if you want to expose the app publicly.
- The notebook expects the dataset file to be available in the same folder as the notebook.
