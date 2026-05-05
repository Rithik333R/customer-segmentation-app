import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", layout="wide")

st.title("🛒 Customer Segmentation Using K-Means")

st.markdown("Upload dataset or use default dataset")

# Option: use uploaded file OR default
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("Mall_Customers.csv")
        st.info("Using default dataset")
    except:
        st.warning("Please upload dataset")
        st.stop()

st.subheader("Data Preview")
st.dataframe(df.head())

required_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']

if all(col in df.columns for col in required_cols):

    X = df[required_cols]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    st.success("Data scaled")

    # Elbow Method
    wcss = []
    for i in range(1, 11):
        km = KMeans(n_clusters=i, random_state=42, n_init=10)
        km.fit(X_scaled)
        wcss.append(km.inertia_)

    fig, ax = plt.subplots()
    ax.plot(range(1, 11), wcss, marker='o')
    ax.set_title("Elbow Method")
    st.pyplot(fig)

    # Select K
    k = st.slider("Select Number of Clusters", 2, 10, 5)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    st.success(f"Model trained with K={k}")

    # Plot clusters
    fig2, ax2 = plt.subplots()
    sns.scatterplot(
        data=df,
        x='Annual Income (k$)',
        y='Spending Score (1-100)',
        hue='Cluster',
        palette='tab10',
        ax=ax2
    )
    st.pyplot(fig2)

    # Insights
    st.subheader("Cluster Insights")
    st.dataframe(
        df.groupby('Cluster')[required_cols].mean().round(1)
    )

else:
    st.error("Dataset must contain required columns!")