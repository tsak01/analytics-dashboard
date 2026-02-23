import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
import streamlit as st
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="Analytics Dashboard", layout="wide")

st.write("API Key loaded:", os.getenv("GOOGLE_API_KEY") is not None)

st.title("📊 Analytics Dashboard")
st.markdown("Upload any CSV file and get instant insights from your data.")
st.divider()

uploaded_file = st.file_uploader("Upload your CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.warning("Please upload a CSV file to get started.")
    st.stop()

st.subheader("Raw Data")
st.dataframe(df)
st.write("Rows:", df.shape[0])
st.write("Columns:", df.shape[1])

st.subheader("Column Information")
st.write(df.dtypes)

st.subheader("Missing Values")
st.write(df.isnull().sum())

st.subheader("Summary Statistics")
st.write(df.describe())

st.subheader("Select Target Column")
target = st.selectbox("Which column do you want to predict?", df.columns)
st.write("You selected:", target)

st.subheader("Problem Type")
if df[target].dtype == 'object':
    problem_type = 'classification'
else:
    problem_type = 'regression'
st.write("Detected problem type:", problem_type)

st.divider()
st.subheader("Model Training")

X = df.drop(columns=[target])
y = df[target]
X = X.select_dtypes(include=['float64', 'int64'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

if problem_type == 'classification':
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = accuracy_score(y_test, predictions)
    st.write("Accuracy:", round(score, 2))
else:
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = mean_squared_error(y_test, predictions)
    st.write("Mean Squared Error:", round(score, 2))

st.divider()
st.subheader("Feature Importance")

if problem_type == 'classification':
    importance = abs(model.coef_[0])
else:
    importance = abs(model.coef_)

feature_names = X.columns
fig, ax = plt.subplots()
ax.barh(feature_names, importance)
ax.set_xlabel("Importance Score")
plt.tight_layout()
st.pyplot(fig)

st.subheader("AI Insight Summary")
best_feature = feature_names[importance.argmax()]

data_summary = f"""
Dataset has {df.shape[0]} rows and {df.shape[1]} columns.
Problem type: {problem_type}.
Target column: {target}.
Model accuracy: {round(score * 100, 1)}%.
Most important feature: {best_feature}.
"""

try:
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    gemini = genai.GenerativeModel("gemini-2.0-flash")
    response = gemini.generate_content(
        f"You are a data science assistant. Give a short 3-4 sentence insight summary for this analysis: {data_summary}")
    st.write(response.text)
except Exception as e:
    st.warning("AI insight temporarily unavailable. Try again in a moment.")

st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(include=['float64', 'int64'])
corr = numeric_df.corr()

fig2, ax2 = plt.subplots()
im = ax2.imshow(corr, cmap='coolwarm')
ax2.set_xticks(range(len(corr.columns)))
ax2.set_yticks(range(len(corr.columns)))
ax2.set_xticklabels(corr.columns, rotation=45, ha='right')
ax2.set_yticklabels(corr.columns)
plt.colorbar(im, ax=ax2)
plt.tight_layout()
st.pyplot(fig2)
