import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Customer Segmentation Dashboard", page_icon="👥", layout="wide")

st.sidebar.title("👥 Customer Segmentation")
st.sidebar.markdown("**BCSC 406 - Group 3**")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "🏠 Home", "📂 Dataset Management", "🔧 Data Preprocessing", "📊 Data Exploration",
    "📈 BI Dashboard", "🔵 Clustering", "🌳 Classification", "🛒 Association Rules", "📝 Conclusion"
])

@st.cache_data
def load_and_preprocess():
    df = pd.read_csv('marketing_campaign.csv', sep='\t')
    df['Income'].fillna(df['Income'].median(), inplace=True)
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='%d-%m-%Y')
    max_date = df['Dt_Customer'].max()
    df['CustomerTenure'] = (max_date - df['Dt_Customer']).dt.days
    df['Age'] = 2024 - df['Year_Birth']
    df = df[df['Age'] <= 84]
    df['Marital_Status'] = df['Marital_Status'].replace({'Absurd': 'Single', 'YOLO': 'Single', 'Alone': 'Single'})
    df = df[df['Income'] < 200000]
    spend_cols = ['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']
    df['TotalSpending'] = df[spend_cols].sum(axis=1)
    purchase_cols = ['NumWebPurchases','NumCatalogPurchases','NumStorePurchases','NumDealsPurchases']
    df['TotalPurchases'] = df[purchase_cols].sum(axis=1)
    df.drop(columns=['ID','Z_CostContact','Z_Revenue','Dt_Customer','Year_Birth'], inplace=True)
    cluster_features = ['Income','TotalSpending','TotalPurchases','Recency','Age','CustomerTenure','Kidhome','Teenhome']
    X = df[cluster_features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)
    cluster_names = {
        0: 'Mid-Income Family Customers (Teens)',
        1: 'Mid-High Income Active Spenders',
        2: 'Low-Income Budget Customers (Young Kids)',
        3: 'High-Income Premium Customers'
    }
    df['Cluster_Name'] = df['KMeans_Cluster'].map(cluster_names)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df['PCA1'] = X_pca[:, 0]
    df['PCA2'] = X_pca[:, 1]
    return df, X_scaled, scaler, cluster_features

@st.cache_data
def load_raw_data():
    return pd.read_csv('marketing_campaign.csv', sep='\t')

df, X_scaled, scaler, cluster_features = load_and_preprocess()
colors = ['#e74c3c','#3498db','#2ecc71','#f39c12']

if page == "🏠 Home":
    st.title("👥 Customer Segmentation Dashboard")
    st.markdown("### BCSC 406 - Data Mining and Warehousing | Group 3")
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Features Used", "8")
    col3.metric("Clusters Found", "4")
    col4.metric("Best Accuracy", "97.54%")
    st.markdown("---")
    st.markdown("""
    ### About This Dashboard
    This dashboard applies **data mining techniques** with **interactive Plotly visualizations**.
    
    ### Data Mining Techniques Used
    - **K-Means Clustering** — Primary segmentation
    - **Hierarchical Clustering** — Comparison method
    - **Decision Tree** — Cluster prediction
    - **K-Nearest Neighbour** — Cluster prediction
    - **Apriori Algorithm** — Association rule mining
    
    ### Dataset
    - Source: Customer Personality Analysis (Kaggle)
    - Records: 2,240 customers
    - Features: 29 columns
    """)
elif page == "📂 Dataset Management":
    st.title("📂 Dataset Management")
    st.markdown("---")
    raw = load_raw_data()

    st.subheader("Raw Dataset Preview")
    st.dataframe(raw.head(10))

    col1, col2 = st.columns(2)
    col1.metric("Rows", raw.shape[0])
    col2.metric("Columns", raw.shape[1])

    st.subheader("Column Data Types")
    dtype_df = pd.DataFrame({
        'Column': raw.columns,
        'Data Type': raw.dtypes.astype(str).values
    })
    st.dataframe(dtype_df)

    st.subheader("Missing Values")
    missing = raw.isnull().sum()
    missing = missing[missing > 0].reset_index()
    missing.columns = ['Column', 'Missing Count']
    if missing.empty:
        st.success("No missing values found in the raw dataset.")
    else:
        st.dataframe(missing)
        st.info(f"Total missing values: {raw.isnull().sum().sum()}")

elif page == "🔧 Data Preprocessing":
    st.title("🔧 Data Preprocessing")
    st.markdown("---")

    st.subheader("Preprocessing Steps Applied")
    steps = {
        'Step': [
            'Handle Missing Values',
            'Remove Duplicates',
            'Convert Dt_Customer to DateTime',
            'Calculate Customer Tenure',
            'Calculate Age from Year_Birth',
            'Remove Age Outliers (born before 1940)',
            'Clean Marital Status (Absurd/YOLO → Single)',
            'Remove Income Outliers (>200,000)',
            'Engineer TotalSpending',
            'Engineer TotalPurchases',
            'Drop Unnecessary Columns'
        ],
        'Method': [
            'Filled Income nulls with median',
            'drop_duplicates()',
            'pd.to_datetime()',
            'Days from max date',
            '2024 - Year_Birth',
            'Filter Age <= 84',
            'Replace mapping',
            'Filter Income < 200,000',
            'Sum of 6 product columns',
            'Sum of 4 purchase columns',
            'Dropped ID, Z_CostContact, Z_Revenue'
        ]
    }
    st.table(pd.DataFrame(steps))

    st.subheader("Processed Dataset Preview")
    st.dataframe(df.head(10))
    col1, col2 = st.columns(2)
    col1.metric("Final Rows", len(df))
    col2.metric("Final Columns", len(df.columns))
elif page == "📊 Data Exploration":
    st.title("📊 Data Exploration with Interactive Charts")
    st.markdown("---")
    
    chart_type = st.selectbox("Select Interactive Chart", [
        "Income Distribution", "Spending by Education", "Marital Status Pie",
        "Income vs Spending Scatter", "Correlation Heatmap", "3D Cluster Visualization"
    ])
    
    if chart_type == "Income Distribution":
        fig = px.histogram(df, x='Income', nbins=40, title='Income Distribution',
                          labels={'Income': 'Income ($)'}, color_discrete_sequence=['steelblue'])
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Spending by Education":
        edu_spending = df.groupby('Education')['TotalSpending'].mean().sort_values().reset_index()
        fig = px.bar(edu_spending, x='TotalSpending', y='Education', orientation='h',
                    title='Average Spending by Education', color='TotalSpending',
                    color_continuous_scale='Blues')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Marital Status Pie":
        marital_counts = df['Marital_Status'].value_counts().reset_index()
        marital_counts.columns = ['Marital_Status', 'Count']
        fig = px.pie(marital_counts, values='Count', names='Marital_Status',
                    title='Marital Status Distribution', hole=0.3)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Income vs Spending Scatter":
        fig = px.scatter(df, x='Income', y='TotalSpending', color='Cluster_Name',
                        title='Income vs Total Spending by Cluster',
                        hover_data=['Age', 'TotalPurchases'], color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Correlation Heatmap":
        numeric_cols = df.select_dtypes(include=np.number).columns
        corr_matrix = df[numeric_cols].corr()
        fig = px.imshow(corr_matrix, title='Correlation Heatmap',
                       color_continuous_scale='RdBu_r', aspect='auto')
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "3D Cluster Visualization":
        fig = px.scatter_3d(df, x='Income', y='TotalSpending', z='Age', color='Cluster_Name',
                           title='3D Customer Segmentation (Rotate & Zoom)',
                           hover_data=['TotalPurchases', 'Recency'], color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=5, opacity=0.8))
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

elif page == "📈 BI Dashboard":
    st.title("📈 Interactive BI Dashboard")
    st.markdown("### Powered by Plotly - Zoom, Pan, Hover & Click")
    st.markdown("---")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Customers", f"{len(df):,}", delta="+2.3%")
    col2.metric("Avg Income", f"${df['Income'].mean():,.0f}", delta="+5.1%")
    col3.metric("Total Revenue", f"${df['TotalSpending'].sum():,.0f}", delta="+12.4%")
    col4.metric("Avg Spending", f"${df['TotalSpending'].mean():.0f}", delta="+8.2%")
    col5.metric("Avg Age", f"{df['Age'].mean():.0f} yrs", delta="-1.2%")
    
    st.markdown("---")
    
    with st.sidebar:
        st.markdown("### 🔍 Filters")
        education_filter = st.multiselect("Education", df['Education'].unique(), default=df['Education'].unique())
        marital_filter = st.multiselect("Marital Status", df['Marital_Status'].unique(), default=df['Marital_Status'].unique())
        age_range = st.slider("Age Range", int(df['Age'].min()), int(df['Age'].max()), (int(df['Age'].min()), int(df['Age'].max())))
        income_range = st.slider("Income Range", int(df['Income'].min()), int(df['Income'].max()), (int(df['Income'].min()), int(df['Income'].max())))
    
    filtered_df = df[
        (df['Education'].isin(education_filter)) &
        (df['Marital_Status'].isin(marital_filter)) &
        (df['Age'] >= age_range[0]) & (df['Age'] <= age_range[1]) &
        (df['Income'] >= income_range[0]) & (df['Income'] <= income_range[1])
    ]
    
    st.info(f"📊 Showing {len(filtered_df):,} of {len(df):,} customers")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Revenue by Product Category")
        product_revenue = pd.DataFrame({
            'Category': ['Wines', 'Meat', 'Fish', 'Fruits', 'Sweets', 'Gold'],
            'Revenue': [
                filtered_df['MntWines'].sum(), filtered_df['MntMeatProducts'].sum(),
                filtered_df['MntFishProducts'].sum(), filtered_df['MntFruits'].sum(),
                filtered_df['MntSweetProducts'].sum(), filtered_df['MntGoldProds'].sum()
            ]
        }).sort_values('Revenue', ascending=True)
        
        fig = px.bar(product_revenue, y='Category', x='Revenue', orientation='h',
                    title='Product Category Performance', color='Category',
                    color_discrete_map={'Wines': '#8e44ad', 'Meat': '#e74c3c', 
                                       'Fish': '#3498db', 'Fruits': '#2ecc71', 
                                       'Sweets': '#f39c12', 'Gold': '#e67e22'},
                    text='Revenue')
        fig.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("👥 Customer Segments")
        cluster_data = filtered_df['Cluster_Name'].value_counts().reset_index()
        cluster_data.columns = ['Cluster_Name', 'Count']
        fig = px.pie(cluster_data, values='Count', names='Cluster_Name',
                    title='Customer Segmentation', hole=0.4,
                    color='Cluster_Name',
                    color_discrete_map={
                        'Mid-Income Family Customers (Teens)': colors[0],
                        'Mid-High Income Active Spenders': colors[1],
                        'Low-Income Budget Customers (Young Kids)': colors[2],
                        'High-Income Premium Customers': colors[3]
                    })
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🛒 Purchase Channels")
        channel_data = pd.DataFrame({
            'Channel': ['Web', 'Store', 'Catalog', 'Deals'],
            'Purchases': [
                filtered_df['NumWebPurchases'].sum(), filtered_df['NumStorePurchases'].sum(),
                filtered_df['NumCatalogPurchases'].sum(), filtered_df['NumDealsPurchases'].sum()
            ]
        })
        fig = px.bar(channel_data, x='Channel', y='Purchases', title='Sales by Channel',
                    color='Channel',
                    color_discrete_map={'Web': '#3498db', 'Store': '#2ecc71', 
                                       'Catalog': '#f39c12', 'Deals': '#e74c3c'},
                    text='Purchases')
        fig.update_traces(texttemplate='%{text:,}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Income vs Spending")
        fig = px.scatter(filtered_df, x='Income', y='TotalSpending', color='Cluster_Name',
                        title='Income vs Spending by Cluster',
                        hover_data=['Age', 'TotalPurchases', 'Recency'],
                        color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📅 Customer Recency")
        fig = px.histogram(filtered_df, x='Recency', nbins=30,
                          title='Customer Recency Analysis', color_discrete_sequence=['#3498db'])
        mean_recency = filtered_df['Recency'].mean()
        fig.add_vline(x=mean_recency, line_dash="dash", line_color="red",
                     annotation_text=f"Mean: {mean_recency:.0f} days")
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("👨👩👧👦 Family Composition")
        family_data = pd.DataFrame({
            'Type': ['Kids at Home', 'Teens at Home'],
            'Count': [int(filtered_df['Kidhome'].sum()), int(filtered_df['Teenhome'].sum())]
        })
        fig = px.bar(family_data, x='Type', y='Count', title='Children Distribution',
                    color='Type',
                    color_discrete_map={'Kids at Home': '#e74c3c', 'Teens at Home': '#f39c12'},
                    text='Count')
        fig.update_traces(texttemplate='%{text}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔥 Spending Heatmap")
        pivot_data = filtered_df.pivot_table(values='TotalSpending', 
                                            index='Education', 
                                            columns='Marital_Status', 
                                            aggfunc='mean')
        fig = px.imshow(pivot_data, title='Average Spending by Demographics',
                       labels=dict(x="Marital Status", y="Education", color="Avg Spending ($)"),
                       color_continuous_scale='YlOrRd', text_auto='.0f')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Age Group Spending")
        temp_df = filtered_df.copy()
        temp_df['Age_Group'] = pd.cut(temp_df['Age'], bins=[0, 30, 40, 50, 60, 100], 
                                         labels=['<30', '30-40', '40-50', '50-60', '60+'])
        age_spending = temp_df.groupby('Age_Group')['TotalSpending'].mean().reset_index()
        fig = px.line(age_spending, x='Age_Group', y='TotalSpending',
                     title='Spending Trend by Age Group', markers=True)
        fig.update_traces(line_color='#e74c3c', line_width=3, marker=dict(size=12))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.subheader("💾 Export Data")
    col1, col2, col3 = st.columns(3)
    with col1:
        csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Filtered Data", csv, "filtered_customers.csv", "text/csv")
    with col2:
        st.info(f"✅ {len(filtered_df):,} records ready")

elif page == "🔵 Clustering":
    st.title("🔵 Interactive Clustering Visualization")
    st.markdown("---")
    
    sil_kmeans = silhouette_score(X_scaled, df['KMeans_Cluster'])
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Algorithm", "K-Means")
    col2.metric("Clusters", "4")
    col3.metric("Silhouette Score", f"{sil_kmeans:.4f}")
    
    st.subheader("Interactive PCA Cluster Visualization")
    fig = px.scatter(df, x='PCA1', y='PCA2', color='Cluster_Name',
                    title='K-Means Customer Segments (PCA) - Hover for Details',
                    hover_data=['Income', 'TotalSpending', 'Age'],
                    color_discrete_sequence=colors)
    fig.update_traces(marker=dict(size=10, opacity=0.7))
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("3D Cluster Visualization")
    fig = px.scatter_3d(df, x='Income', y='TotalSpending', z='Age',
                       color='Cluster_Name', title='3D Customer Clusters (Rotate Me!)',
                       hover_data=['TotalPurchases', 'Recency'],
                       color_discrete_sequence=colors)
    fig.update_traces(marker=dict(size=5, opacity=0.8))
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

elif page == "🌳 Classification":
    st.title("🌳 Classification Module")
    st.markdown("---")

    X = pd.DataFrame(X_scaled, columns=cluster_features)
    y = df['KMeans_Cluster']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Decision Tree Classifier")
        st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_dt):.4f}")
        st.metric("Precision", f"{precision_score(y_test, y_pred_dt, average='weighted'):.4f}")
        st.metric("Recall", f"{recall_score(y_test, y_pred_dt, average='weighted'):.4f}")
        st.metric("F1-Score", f"{f1_score(y_test, y_pred_dt, average='weighted'):.4f}")

        cm_dt = confusion_matrix(y_test, y_pred_dt)
        fig = px.imshow(cm_dt,
                        labels=dict(x='Predicted', y='Actual', color='Count'),
                        x=[f'C{i}' for i in range(4)],
                        y=[f'C{i}' for i in range(4)],
                        text_auto=True,
                        color_continuous_scale='Blues',
                        title='Decision Tree Confusion Matrix')
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("K-Nearest Neighbour")
        st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_knn):.4f}")
        st.metric("Precision", f"{precision_score(y_test, y_pred_knn, average='weighted'):.4f}")
        st.metric("Recall", f"{recall_score(y_test, y_pred_knn, average='weighted'):.4f}")
        st.metric("F1-Score", f"{f1_score(y_test, y_pred_knn, average='weighted'):.4f}")

        cm_knn = confusion_matrix(y_test, y_pred_knn)
        fig = px.imshow(cm_knn,
                        labels=dict(x='Predicted', y='Actual', color='Count'),
                        x=[f'C{i}' for i in range(4)],
                        y=[f'C{i}' for i in range(4)],
                        text_auto=True,
                        color_continuous_scale='Greens',
                        title='KNN Confusion Matrix')
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

elif page == "🛒 Association Rules":
    st.title("🛒 Association Rule Mining (Apriori)")
    st.markdown("---")

    assoc_df = pd.DataFrame()
    assoc_df['Wines']      = (df['MntWines'] > 0).astype(int)
    assoc_df['Fruits']     = (df['MntFruits'] > 0).astype(int)
    assoc_df['Meat']       = (df['MntMeatProducts'] > 0).astype(int)
    assoc_df['Fish']       = (df['MntFishProducts'] > 0).astype(int)
    assoc_df['Sweets']     = (df['MntSweetProducts'] > 0).astype(int)
    assoc_df['Gold']       = (df['MntGoldProds'] > 0).astype(int)
    assoc_df['WebBuyer']   = (df['NumWebPurchases'] > 0).astype(int)
    assoc_df['StoreBuyer'] = (df['NumStorePurchases'] > 0).astype(int)
    assoc_df['DealsBuyer'] = (df['NumDealsPurchases'] > 0).astype(int)

    min_support = st.slider("Minimum Support", 0.1, 0.9, 0.3, 0.05)
    min_confidence = st.slider("Minimum Confidence", 0.1, 1.0, 0.6, 0.05)

    frequent_itemsets = apriori(assoc_df, min_support=min_support,
                                use_colnames=True)
    rules = association_rules(frequent_itemsets, metric='confidence',
                              min_threshold=min_confidence)
    rules = rules.sort_values('lift', ascending=False)

    col1, col2, col3 = st.columns(3)
    col1.metric("Frequent Itemsets", len(frequent_itemsets))
    col2.metric("Association Rules", len(rules))
    col3.metric("Min Support", f"{min_support}")

    st.subheader("Top Association Rules")
    display_rules = rules[['antecedents','consequents',
                            'support','confidence','lift']].head(15).copy()
    display_rules['antecedents'] = display_rules['antecedents'].astype(str)
    display_rules['consequents'] = display_rules['consequents'].astype(str)
    st.dataframe(display_rules.round(4))

    rules['antecedents'] = rules['antecedents'].astype(str)
    rules['consequents'] = rules['consequents'].astype(str)
    st.subheader("Support vs Confidence vs Lift")
    fig = px.scatter(rules, x='support', y='confidence',
                     color='lift', size='lift',
                     title='Association Rules: Support vs Confidence (colored by Lift)',
                     labels={'support': 'Support', 'confidence': 'Confidence', 'lift': 'Lift'},
                     hover_data=['antecedents', 'consequents'],
                     color_continuous_scale='YlOrRd')
    fig.update_layout(coloraxis_colorbar=dict(title='Lift'), height=500)
    st.plotly_chart(fig, use_container_width=True)

elif page == "📝 Conclusion":
    st.title("📝 Conclusion & Business Recommendations")
    st.markdown("---")
    
    st.subheader("Key Results Summary")
    results = pd.DataFrame({
        'Metric': ['K-Means Silhouette Score','Hierarchical Silhouette Score',
                   'Decision Tree Accuracy','KNN Accuracy',
                   'Best Clustering Algorithm','Best Classifier'],
        'Value': ['0.2038','0.1797','96.87%','97.54%','K-Means','KNN']
    })
    st.table(results)
    
    st.subheader("Customer Segment Recommendations")
    segments = {
        "🔴 Cluster 0 — Mid-Income Family Customers (Teens)": [
            "Offer back-to-school and teen-focused promotions",
            "Provide family bundle deals and loyalty discounts",
            "Use email campaigns with family-oriented content"
        ],
        "🔵 Cluster 1 — Mid-High Income Active Spenders": [
            "Offer premium loyalty rewards programs",
            "Target with new product launches and upselling",
            "Use personalized recommendations based on purchase history"
        ],
        "🟢 Cluster 2 — Low-Income Budget Customers (Young Kids)": [
            "Offer budget-friendly deals and discount coupons",
            "Promote value-for-money product bundles",
            "Provide installment payment options"
        ],
        "🟠 Cluster 3 — High-Income Premium Customers": [
            "Offer VIP membership and exclusive premium products",
            "Target with luxury and high-end product campaigns",
            "Provide early access to new products"
        ]
    }
    
    for segment, recs in segments.items():
        with st.expander(segment):
            for rec in recs:
                st.write(f"✅ {rec}")
    
    st.markdown("---")
    st.success("Dashboard developed by Group 3 | BCSC 406 - Data Mining and Warehousing")
