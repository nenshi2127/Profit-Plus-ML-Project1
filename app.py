# PROFIT PLUS - STREAMLIT LIVE WEB APPLICATION
# Dashboard + EDA + ML Models + City Chatbot + Prediction

import io
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Profit Plus | Business Analytics",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

GREEN = "#16a34a"
RED = "#dc2626"
BLUE = "#2563eb"


# -------------------------- HELPERS --------------------------

def money(value):
    try:
        return f"₹{float(value):,.0f}"
    except (TypeError, ValueError):
        return "₹0"


def style_profit_loss(value):
    color = GREEN if value >= 0 else RED
    return f"color: {color}; font-weight: bold;"


def load_excel(uploaded_file):
    data = pd.read_excel(uploaded_file)
    data.columns = data.columns.astype(str).str.strip()
    return data


def prepare_data(raw_df):
    df = raw_df.copy()
    df = df.drop_duplicates().copy()

    required = ["Sales", "Cost_Price", "Profit"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "Excel fileમાં જરૂરી columns નથી: "
            + ", ".join(missing)
            + ". Required columns: Sales, Cost_Price, Profit"
        )

    for column in ["Sales", "Cost_Price", "Profit"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    date_columns = [
        column for column in df.columns if "date" in column.lower()
    ]
    for column in date_columns:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    if date_columns:
        date_col = date_columns[0]
        df["Year"] = df[date_col].dt.year
        df["Month"] = df[date_col].dt.month

    # Profit cannot be imputed safely because it defines the target.
    df = df.dropna(subset=["Profit"]).copy()
    if df.empty:
        raise ValueError("Profit columnમાં કોઈ valid numeric record મળ્યો નથી.")

    df["Profit_Status"] = np.where(df["Profit"] >= 0, "PROFIT", "LOSS")

    # Fill missing feature values.
    for column in df.columns:
        if column in ["Profit_Status", "Profit"]:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            median_value = df[column].median()
            df[column] = df[column].fillna(
                0 if pd.isna(median_value) else median_value
            )
        else:
            modes = df[column].mode(dropna=True)
            fill_value = modes.iloc[0] if not modes.empty else "Unknown"
            df[column] = df[column].fillna(fill_value).astype(str)

    return df, date_columns


def train_models(df, date_columns):
    target = "Profit_Status"

    # Exclude fields that directly reveal the target or are identifiers.
    exclude = {
        target, "Profit", "Sales", "Cost_Price",
        "Order_ID", "OrderID", "Transaction_ID", "Customer_ID"
    }
    exclude.update(date_columns)

    feature_columns = [
        column for column in df.columns if column not in exclude
    ]

    # If no usable features remain, fail with a clear message.
    if not feature_columns:
        raise ValueError(
            "ML માટે કોઈ feature column મળ્યો નથી. "
            "Datasetમાં City, Category, Quantity, Product વગેરે columns ઉમેરો."
        )

    X = df[feature_columns].copy()
    y = df[target].copy()

    # Remove columns that have only one unique value.
    constant_columns = [
        column for column in X.columns if X[column].nunique(dropna=False) <= 1
    ]
    X = X.drop(columns=constant_columns)
    feature_columns = X.columns.tolist()

    if X.shape[1] == 0:
        raise ValueError("બધા feature columns constant છે; ML training શક્ય નથી.")

    class_counts = y.value_counts()
    if len(class_counts) < 2:
        raise ValueError("Profit અથવા Loss માંથી એક જ class છે. બંને classes જરૂરી છે.")
    if class_counts.min() < 2:
        raise ValueError("દરેક Profit/Loss classમાં ઓછામાં ઓછા 2 records જરૂરી છે.")

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [
        column for column in X.columns if column not in numeric_features
    ]

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    # 60% train, 20% validation, 20% test.
    try:
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_train_full, y_train_full, test_size=0.25,
            random_state=42, stratify=y_train_full
        )
    except ValueError as error:
        raise ValueError(
            "Dataset બહુ નાનું છે અથવા class distribution split માટે યોગ્ય નથી. "
            "વધુ records ઉમેરો. Details: " + str(error)
        )

    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42, max_depth=10
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "SVM": SVC(kernel="rbf", C=1.0)
    }

    trained_models = {}
    result_rows = []

    progress = st.progress(0, text="Machine Learning models train થઈ રહ્યા છે...")
    for index, (model_name, classifier) in enumerate(models.items()):
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])
        pipeline.fit(X_train, y_train)

        train_pred = pipeline.predict(X_train)
        validation_pred = pipeline.predict(X_validation)
        test_pred = pipeline.predict(X_test)

        result_rows.append({
            "Model": model_name,
            "Training Accuracy": accuracy_score(y_train, train_pred),
            "Validation Accuracy": accuracy_score(y_validation, validation_pred),
            "Testing Accuracy": accuracy_score(y_test, test_pred),
            "Precision": precision_score(
                y_test, test_pred, average="weighted", zero_division=0
            ),
            "Recall": recall_score(
                y_test, test_pred, average="weighted", zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, test_pred, average="weighted", zero_division=0
            )
        })
        trained_models[model_name] = pipeline
        progress.progress(
            (index + 1) / len(models),
            text=f"{model_name} training પૂર્ણ"
        )

    progress.empty()
    results = pd.DataFrame(result_rows).sort_values(
        "Testing Accuracy", ascending=False
    ).reset_index(drop=True)

    best_name = results.iloc[0]["Model"]
    best_model = trained_models[best_name]
    best_prediction = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_prediction, labels=["PROFIT", "LOSS"])
    report = classification_report(
        y_test, best_prediction, zero_division=0, output_dict=True
    )

    return {
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "trained_models": trained_models,
        "results": results,
        "best_name": best_name,
        "best_model": best_model,
        "X_test": X_test,
        "y_test": y_test,
        "best_prediction": best_prediction,
        "confusion_matrix": cm,
        "classification_report": report
    }


def city_summary(df):
    if "City" not in df.columns:
        return pd.DataFrame(columns=["City", "Sales", "Profit", "Margin"])
    result = df.groupby("City", dropna=False).agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    ).reset_index()
    result["Margin"] = np.where(
        result["Sales"] != 0,
        result["Profit"] / result["Sales"] * 100,
        0
    )
    return result.sort_values("Profit", ascending=False)


def chatbot_answer(question, df, city_df, model_info):
    message = question.lower().strip()

    if any(word in message for word in ["hello", "hi", "hey", "હેલો", "હાય"]):
        return (
            "Hello! 👋 હું Profit Plus Assistant છું. "
            "તમે Total Sales, Total Profit, Best Model, Accuracy અથવા કોઈપણ City વિશે પૂછી શકો છો."
        )

    total_sales = df["Sales"].sum()
    total_cost = df["Cost_Price"].sum()
    total_profit = df["Profit"].sum()
    avg_profit = df["Profit"].mean()
    margin = total_profit / total_sales * 100 if total_sales else 0
    profit_count = int((df["Profit_Status"] == "PROFIT").sum())
    loss_count = int((df["Profit_Status"] == "LOSS").sum())

    if "best model" in message or "best algorithm" in message or "બેસ્ટ મોડલ" in message:
        row = model_info["results"].iloc[0]
        return (
            f"🏆 Best Model: {model_info['best_name']}\n\n"
            f"Testing Accuracy: {row['Testing Accuracy'] * 100:.2f}%"
        )

    if "accuracy" in message or "ચોકસાઈ" in message:
        row = model_info["results"].iloc[0]
        return (
            f"🎯 Best Model ({model_info['best_name']}) ની Testing Accuracy "
            f"{row['Testing Accuracy'] * 100:.2f}% છે."
        )

    if "total profit" in message or "કુલ profit" in message or "કુલ નફો" in message:
        return f"💰 Total Profit: {money(total_profit)}"

    if "total sales" in message or "કુલ sales" in message or "કુલ વેચાણ" in message:
        return f"💵 Total Sales: {money(total_sales)}"

    if "total cost" in message or "કુલ ખર્ચ" in message:
        return f"💸 Total Cost: {money(total_cost)}"

    if "average profit" in message or "સરેરાશ નફો" in message:
        return f"📊 Average Profit: {money(avg_profit)}"

    if "profit margin" in message or "માર્જિન" in message:
        return f"📈 Overall Profit Margin: {margin:.2f}%"

    if "loss" in message and ("total" in message or "કેટલા" in message):
        return f"🔴 Loss Records: {loss_count:,}"

    if "profit" in message and ("records" in message or "કેટલા" in message):
        return f"🟢 Profit Records: {profit_count:,}"

    # Find a city mentioned in the user's question.
    selected = None
    if not city_df.empty:
        for city in city_df["City"].astype(str).unique():
            if city.lower() in message:
                selected = city_df[
                    city_df["City"].astype(str).str.lower() == city.lower()
                ].iloc[0]
                break

    if selected is not None:
        city_name = str(selected["City"])
        city_sales = float(selected["Sales"])
        city_profit = float(selected["Profit"])
        city_margin = float(selected["Margin"])

        increase_match = re.search(
            r"([\d,]+)\s*(?:increase|વધાર|બઢાવ)", message
        )
        if increase_match is None:
            increase_match = re.search(
                r"(?:increase|વધાર|બઢાવ)\D*([\d,]+)", message
            )

        if increase_match:
            amount = float(increase_match.group(1).replace(",", ""))
            additional_profit = amount * city_margin / 100
            return (
                f"📍 City: {city_name}\n\n"
                f"💵 Current Sales: {money(city_sales)}\n"
                f"💰 Current Profit: {money(city_profit)}\n"
                f"📊 Current Profit Margin: {city_margin:.2f}%\n\n"
                f"📈 Sales Increase: {money(amount)}\n"
                f"💵 Expected New Sales: {money(city_sales + amount)}\n"
                f"💰 Expected Additional Profit: {money(additional_profit)}\n"
                f"🏆 Expected New Profit: {money(city_profit + additional_profit)}\n\n"
                "નોંધ: આ estimate શહેરના historical profit margin પર આધારિત છે."
            )

        return (
            f"📍 City: {city_name}\n\n"
            f"💵 Total Sales: {money(city_sales)}\n"
            f"💰 Total Profit: {money(city_profit)}\n"
            f"📊 Profit Margin: {city_margin:.2f}%"
        )

    if "decision tree" in message:
        return "Decision Tree એક supervised Machine Learning algorithm છે, જે decision rules દ્વારા classification કરે છે."
    if "random forest" in message:
        return "Random Forest ઘણા Decision Treesને જોડીને prediction કરે છે અને classification માટે ઉપયોગી છે."
    if "svm" in message:
        return "SVM એટલે Support Vector Machine. તે supervised Machine Learning classification algorithm છે."
    if "project" in message or "પ્રોજેક્ટ" in message:
        return "Profit Plus project Indian business recordsને PROFIT અને LOSSમાં classify કરે છે. તેમાં Decision Tree, Random Forest અને SVM models છે."

    return (
        "માફ કરજે, આ પ્રશ્ન સમજાયો નથી. આ રીતે પૂછો:\n\n"
        "• Total Profit\n• Total Sales\n• Total Cost\n• Best Model\n"
        "• Accuracy\n• Surat sales\n• Surat sales 50000 increase\n"
        "• Decision Tree / Random Forest / SVM"
    )


# -------------------------- SIDEBAR / DATA --------------------------

st.sidebar.title("💰 PROFIT PLUS")
st.sidebar.caption("Indian Business Profit Classification")
st.sidebar.markdown("---")
st.sidebar.subheader("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "તમારી Excel dataset upload કરો",
    type=["xlsx", "xls"],
    help="Excel fileમાં Sales, Cost_Price અને Profit columns હોવા જરૂરી છે."
)

if uploaded_file is None:
    default_path = Path("Profit_Plus_Indian_20000_Records.xlsx")
    if default_path.exists():
        raw_df = pd.read_excel(default_path)
        st.sidebar.success("Default Excel dataset load થયું.")
    else:
        st.title("💰 Profit Plus Live Dashboard")
        st.info(
            "શરૂ કરવા માટે ડાબી બાજુથી "
            "**Profit_Plus_Indian_20000_Records.xlsx** upload કરો."
        )
        st.markdown(
            "Excel fileમાં ઓછામાં ઓછા આ columns હોવા જરૂરી છે: "
            "`Sales`, `Cost_Price`, `Profit`."
        )
        st.stop()
else:
    raw_df = load_excel(uploaded_file)

try:
    df, date_columns = prepare_data(raw_df)
    model_info = train_models(df, date_columns)
except Exception as error:
    st.error(f"Project શરૂ થઈ શક્યો નથી: {error}")
    st.stop()

cities = city_summary(df)
total_sales = float(df["Sales"].sum())
total_cost = float(df["Cost_Price"].sum())
total_profit = float(df["Profit"].sum())
average_profit = float(df["Profit"].mean())
profit_margin = total_profit / total_sales * 100 if total_sales else 0
profit_count = int((df["Profit_Status"] == "PROFIT").sum())
loss_count = int((df["Profit_Status"] == "LOSS").sum())


# -------------------------- HEADER --------------------------

st.markdown(
    """
    <div style="
        background: linear-gradient(120deg,#1d4ed8,#6d28d9);
        padding: 26px 30px; border-radius: 16px; color: white;
        margin-bottom: 20px;">
        <h1 style="margin:0;">💰 PROFIT PLUS</h1>
        <p style="margin:7px 0 0 0;font-size:17px;">
            Indian Business Profit Classification Dashboard
        </p>
        <p style="margin:5px 0 0 0;opacity:.9;">
            Decision Tree • Random Forest • SVM
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    f"Dataset: {len(df):,} records after cleaning | "
    f"{len(df.columns)} columns | {df['City'].nunique() if 'City' in df.columns else 0} cities"
)


# -------------------------- KPI CARDS --------------------------

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("💵 Total Sales", money(total_sales))
k2.metric("💸 Total Cost", money(total_cost))
k3.metric("💰 Total Profit", money(total_profit))
k4.metric("📊 Average Profit", money(average_profit))
k5.metric("📈 Profit Margin", f"{profit_margin:.2f}%")
k6.metric("📁 Total Records", f"{len(df):,}")

st.markdown("---")

tabs = st.tabs([
    "🏠 Dashboard",
    "📊 EDA Charts",
    "🤖 ML Models",
    "💬 Chatbot",
    "🔮 Prediction",
    "📥 Downloads"
])


# -------------------------- DASHBOARD TAB --------------------------

with tabs[0]:
    left, right = st.columns([1, 1])

    with left:
        st.subheader("🟢 Profit vs 🔴 Loss Records")
        status_df = pd.DataFrame({
            "Status": ["PROFIT", "LOSS"],
            "Records": [profit_count, loss_count]
        })
        fig = px.bar(
            status_df, x="Status", y="Records", color="Status",
            color_discrete_map={"PROFIT": GREEN, "LOSS": RED},
            text="Records"
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Records")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("📦 Category-wise Profit")
        if "Category" in df.columns:
            category_df = df.groupby("Category", dropna=False)["Profit"].sum().reset_index()
            category_df["Status"] = np.where(
                category_df["Profit"] >= 0, "PROFIT", "LOSS"
            )
            fig = px.bar(
                category_df, x="Category", y="Profit", color="Status",
                color_discrete_map={"PROFIT": GREEN, "LOSS": RED},
                text_auto=".2s"
            )
            fig.update_layout(xaxis_title="Category", yaxis_title="Profit (₹)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Datasetમાં Category column નથી.")

    st.subheader("🏙️ City-wise Sales & Profit")
    if not cities.empty:
        city_view = cities.copy()
        st.dataframe(
            city_view.style.format({
                "Sales": "₹{:,.0f}",
                "Profit": "₹{:,.0f}",
                "Margin": "{:.2f}%"
            }).map(style_profit_loss, subset=["Profit"]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Datasetમાં City column નથી.")

    st.subheader("🏆 Best Machine Learning Model")
    best_row = model_info["results"].iloc[0]
    b1, b2, b3 = st.columns(3)
    b1.metric("Best Model", model_info["best_name"])
    b2.metric("Testing Accuracy", f"{best_row['Testing Accuracy'] * 100:.2f}%")
    b3.metric("F1 Score", f"{best_row['F1 Score'] * 100:.2f}%")


# -------------------------- EDA TAB --------------------------

with tabs[1]:
    st.subheader("📊 Profit / Loss Distribution")
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df.loc[df["Profit"] >= 0, "Profit"],
        name="PROFIT", marker_color=GREEN, opacity=0.75
    ))
    fig.add_trace(go.Histogram(
        x=df.loc[df["Profit"] < 0, "Profit"],
        name="LOSS", marker_color=RED, opacity=0.75
    ))
    fig.update_layout(
        barmode="overlay", xaxis_title="Profit Amount (₹)",
        yaxis_title="Frequency"
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📦 Profit / Loss Box Plot")
        fig = px.box(
            df, x="Profit_Status", y="Profit", color="Profit_Status",
            category_orders={"Profit_Status": ["PROFIT", "LOSS"]},
            color_discrete_map={"PROFIT": GREEN, "LOSS": RED}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📈 Sales vs Profit")
        fig = px.scatter(
            df, x="Sales", y="Profit", color="Profit_Status",
            color_discrete_map={"PROFIT": GREEN, "LOSS": RED},
            opacity=0.65
        )
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🧮 Numeric Correlation")
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr(numeric_only=True)
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdYlGn", zmin=-1, zmax=1
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Correlation માટે પૂરતા numeric columns નથી.")


# -------------------------- ML TAB --------------------------

with tabs[2]:
    st.subheader("🤖 Model Performance Comparison")
    results_display = model_info["results"].copy()
    percent_cols = [
        "Training Accuracy", "Validation Accuracy", "Testing Accuracy",
        "Precision", "Recall", "F1 Score"
    ]
    st.dataframe(
        results_display.style.format({column: "{:.2%}" for column in percent_cols}),
        use_container_width=True,
        hide_index=True
    )

    chart_df = results_display.melt(
        id_vars="Model", value_vars=[
            "Training Accuracy", "Validation Accuracy", "Testing Accuracy"
        ],
        var_name="Dataset", value_name="Accuracy"
    )
    fig = px.bar(
        chart_df, x="Model", y="Accuracy", color="Dataset",
        barmode="group", text_auto=".1%"
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.success(
        f"🏆 Best Model: {model_info['best_name']} | "
        f"Testing Accuracy: {best_row['Testing Accuracy'] * 100:.2f}%"
    )

    st.subheader("🎯 Confusion Matrix")
    cm_df = pd.DataFrame(
        model_info["confusion_matrix"],
        index=["Actual PROFIT", "Actual LOSS"],
        columns=["Predicted PROFIT", "Predicted LOSS"]
    )
    fig = px.imshow(
        cm_df, text_auto=True, aspect="auto",
        color_continuous_scale=[[0, "#fee2e2"], [0.5, "#fca5a5"], [1, GREEN]]
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Classification Report")
    report_df = pd.DataFrame(model_info["classification_report"]).transpose()
    st.dataframe(report_df, use_container_width=True)

    st.subheader("🧠 Features used for training")
    st.write(model_info["feature_columns"])


# -------------------------- CHATBOT TAB --------------------------

with tabs[3]:
    st.subheader("🤖 Profit Plus AI Assistant")
    st.write(
        "તમારા business data, cities, sales, profit અને ML models વિશે પ્રશ્ન પૂછો. "
        "આ chatbot datasetના આંકડાઓ પરથી જવાબ આપે છે."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Hello! 👋 હું Profit Plus Assistant છું.\n\n"
                    "Try: `Total Profit`, `Best Model`, `Surat sales`, "
                    "`Surat sales 50000 increase`"
                )
            }
        ]

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("તમારો પ્રશ્ન અહીં લખો...")
    if prompt:
        st.session_state.chat_history.append(
            {"role": "user", "content": prompt}
        )
        answer = chatbot_answer(prompt, df, cities, model_info)
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )
        st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# -------------------------- PREDICTION TAB --------------------------

with tabs[4]:
    st.subheader("🔮 New Business Record Prediction")
    st.write(
        "નીચે recordની details ભરો. Trained best model PROFIT અથવા LOSS predict કરશે."
    )

    feature_columns = model_info["feature_columns"]
    with st.form("prediction_form"):
        input_values = {}
        form_columns = st.columns(2)

        for index, column in enumerate(feature_columns):
            series = df[column]
            with form_columns[index % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    median = float(series.median()) if not series.empty else 0.0
                    input_values[column] = st.number_input(
                        column, value=median, key=f"pred_{column}"
                    )
                else:
                    options = sorted(series.astype(str).dropna().unique().tolist())
                    if not options:
                        options = ["Unknown"]
                    input_values[column] = st.selectbox(
                        column, options=options, key=f"pred_{column}"
                    )

        submitted = st.form_submit_button("🚀 Predict Profit / Loss")

    if submitted:
        input_df = pd.DataFrame([input_values], columns=feature_columns)
        prediction = model_info["best_model"].predict(input_df)[0]
        if prediction == "PROFIT":
            st.success("🟢 Prediction: PROFIT")
        else:
            st.error("🔴 Prediction: LOSS")


# -------------------------- DOWNLOADS TAB --------------------------

with tabs[5]:
    st.subheader("📥 Download Project Outputs")

    results_buffer = io.BytesIO()
    with pd.ExcelWriter(results_buffer, engine="openpyxl") as writer:
        model_info["results"].to_excel(
            writer, index=False, sheet_name="Model Comparison"
        )
        cities.to_excel(writer, index=False, sheet_name="City Summary")
    results_buffer.seek(0)

    st.download_button(
        "⬇️ Download Model Comparison & City Summary (Excel)",
        data=results_buffer,
        file_name="Profit_Plus_Model_Comparison.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.download_button(
        "⬇️ Download Cleaned Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="Profit_Plus_Cleaned_Data.csv",
        mime="text/csv"
    )

    model_buffer = io.BytesIO()
    joblib.dump(model_info["best_model"], model_buffer)
    model_buffer.seek(0)
    st.download_button(
        "⬇️ Download Best ML Model (.pkl)",
        data=model_buffer,
        file_name="Profit_Plus_Best_Model.pkl",
        mime="application/octet-stream"
    )

st.markdown("---")
st.caption(
    "Profit Plus | Streamlit Web App | Green = Profit • Red = Loss | "
    "Model predictions are based on the uploaded dataset."
)
