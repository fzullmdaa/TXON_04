# SuperStore Sales Dashboard

Interactive Streamlit dashboard: metric cards, dropdown and slider filters,
dynamic Plotly charts, data preview, and CSV download.

## Notebook

`analysis.ipynb` holds the analysis and trains the profit model. Run all cells to
regenerate `model.joblib` and `requirements.txt`, then commit both.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Deploy to Streamlit Community Cloud

1. Create a public GitHub repository and upload everything in this folder
   (`app.py` must be at the repository root).
2. Sign in at https://share.streamlit.io with GitHub.
3. Click **Create app**, pick the repository, branch `main`, main file `app.py`.
4. Under **Advanced settings**, pick the Python version you trained with, then click **Deploy**.

**Live app:** _add your link here_
