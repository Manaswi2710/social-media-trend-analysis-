from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scripts.preprocessing import load_and_clean_data
from wordcloud import WordCloud

st.set_page_config(page_title="Social Media Trends Analyzer", layout="wide")

df = load_and_clean_data("data/Cleaned_Viral_Social_Media_Trends.csv")

st.markdown("<h1 style='text-align: center; color: #4A90E2;'>📊 Social Media Trends Analyzer</h1>", unsafe_allow_html=True)
st.write("Explore trending hashtags, platforms, and engagement patterns over time — all in one place.")

st.sidebar.header("⚙️ Filters")
platforms = st.sidebar.multiselect("Select Platforms", df["Platform"].unique(), default=df["Platform"].unique())
regions = st.sidebar.multiselect("Select Regions", df["Region"].unique(), default=df["Region"].unique())
metric = st.sidebar.radio("Engagement Metric", ["Likes", "Shares", "Comments", "Total_Engagement"])

df_filtered = df[df["Platform"].isin(platforms) & df["Region"].isin(regions)]

col1, col2 = st.columns([2,1])

with col1:
    st.subheader("📈 Top Trending Hashtags Over Time")
    top_n = st.slider("Select number of top hashtags", 3, 10, 5)
    top_hashtags = (
        df_filtered.groupby("Hashtag")[metric]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    trend_top = (
        df_filtered[df_filtered["Hashtag"].isin(top_hashtags)]
        .groupby(["Month","Hashtag"])[metric]
        .sum()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10,5))
    sns.lineplot(data=trend_top, x="Month", y=metric, hue="Hashtag", marker="o", ax=ax, linewidth=2.5, palette="Set2")
    plt.title(f"Top {top_n} Hashtags Over Time ({metric})", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)

with col2:
    st.subheader("☁️ Wordcloud of Trending Hashtags")
    month_map = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}
    unique_months = sorted(df["Month"].unique())
    chosen_month = st.selectbox("Pick a Month", unique_months, format_func=lambda x: month_map.get(x, x))
    monthly_data = df_filtered[df_filtered["Month"] == chosen_month]
    if not monthly_data.empty:
        wc = WordCloud(width=600, height=400, background_color="white", colormap="plasma").generate(" ".join(monthly_data["Hashtag"]))
        st.image(wc.to_array(), use_container_width=True)
    else:
        st.info("No data available for this month.")



if not df_filtered.empty:
    # Prepare data
    ml_data = df_filtered.groupby("Hashtag")[["Likes", "Shares", "Comments"]].sum().reset_index()

    # Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(ml_data[["Likes", "Shares", "Comments"]])

    # Apply KMeans
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    ml_data["Cluster"] = kmeans.fit_predict(X_scaled)

    # Map cluster labels to meaningful names
    cluster_means = ml_data.groupby("Cluster")[["Likes", "Shares", "Comments"]].mean().sum(axis=1)
    sorted_clusters = cluster_means.sort_values(ascending=False).index

    cluster_names = {
        sorted_clusters[0]: "🔥 High Engagement",
        sorted_clusters[1]: "⚡ Medium Engagement",
        sorted_clusters[2]: "💤 Low Engagement"
    }

    ml_data["Cluster Label"] = ml_data["Cluster"].map(cluster_names)

    # Show table
    st.write("### Clustered Hashtags")
    st.dataframe(ml_data[["Hashtag", "Cluster Label"]])

    # Visualization
    fig, ax = plt.subplots(figsize=(8,5))
    sns.scatterplot(
        data=ml_data,
        x="Likes",
        y="Shares",
        hue="Cluster Label",
        palette="Set1",
        s=100,
        ax=ax
    )
    plt.title("Hashtag Clusters based on Engagement", fontsize=14, fontweight="bold")
    st.pyplot(fig, use_container_width=True)

else:
    st.info("Not enough data for ML clustering.")
st.subheader("📊 Cluster-wise Hashtag Analysis")

if not ml_data.empty:
    
    # Select cluster to view
    selected_cluster = st.selectbox(
        "Select Cluster",
        ml_data["Cluster Label"].unique()
    )

    cluster_df = ml_data[ml_data["Cluster Label"] == selected_cluster]

    # Sort hashtags by total engagement
    cluster_df["Total"] = cluster_df["Likes"] + cluster_df["Shares"] + cluster_df["Comments"]
    cluster_df = cluster_df.sort_values(by="Total", ascending=False).head(10)

    st.write(f"### Top Hashtags in {selected_cluster}")

    fig, ax = plt.subplots(figsize=(10,5))
    
    sns.barplot(
        data=cluster_df,
        x="Total",
        y="Hashtag",
        ax=ax
    )

    plt.title(f"Top Hashtags in {selected_cluster}", fontsize=14, fontweight="bold")
    plt.xlabel("Total Engagement")
    plt.ylabel("")

    st.pyplot(fig, use_container_width=True)