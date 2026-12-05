# Profit Plus - Streamlit Live Project

## Files
- `app.py` : Main Streamlit application
- `requirements.txt` : Python packages

## Run locally
1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Run:
   `python -m pip install -r requirements.txt`
4. Keep `Profit_Plus_Indian_20000_Records.xlsx` in the same folder OR upload it from the app sidebar.
5. Run:
   `python -m streamlit run app.py`

## Deploy online
1. Upload `app.py`, `requirements.txt`, and your Excel dataset to a GitHub repository.
2. Open Streamlit Community Cloud: https://share.streamlit.io/
3. Sign in with GitHub and select the repository, branch, and `app.py`.
4. Click Deploy.

The Excel dataset must contain `Sales`, `Cost_Price`, and `Profit` columns. The app can also accept an Excel file through its sidebar uploader.

## Notes
- The chatbot answers using built-in data logic; it does not require an OpenAI API key.
- The app trains Decision Tree, Random Forest and SVM models when it starts with a dataset.
- Do not upload private customer information to a public GitHub repository.
