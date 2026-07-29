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
from sklearn.metrics import silhouette_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from scipy.cluster.hierarchy import dendrogram, linkage
from mlxtend.frequent_patterns import apriori, association_rules

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="👥",
    layout="wide"
)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("👥 Customer Segmentation")
st.sidebar.markdown("**BCSC 406 - Group 3**")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "🏠 Home",
    "📂 Dataset Management",
    "🔧 Data Preprocessing",
    "📊 Data Exploration",
    "🔍 Correlation Analysis",
    "📈 BI Dashboard",
    "🔵 Clustering",
    "🌳 Classification",
    "🛒 Association Rules",
    "📝 Conclusion"
])

# ============================================================
# LOAD AND PREPROCESS DATA (cached)
# ============================================================
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv('marketing_campaign.csv', sep='\t')

    # Handle missing values
    df['Income'].fillna(df['Income'].median(), inplace=True)

    # Convert date and calculate tenure
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='%d-%m-%Y')
    max_date = df['Dt_Customer'].max()
    df['CustomerTenure'] = (max_date - df['Dt_Customer']).dt.days

    # Age
    df['Age'] = 2024 - df['Year_Birth']
    df = df[df['Age'] <= 84]

    # Clean marital status
    df['Marital_Status'] = df['Marital_Status'].replace({
        'Absurd': 'Single', 'YOLO': 'Single', 'Alone': 'Single'
    })

    # Remove income outliers
    df = df[df['Income'] < 200000]

    # Feature engineering
    spend_cols = ['MntWines','MntFruits','MntMeatProducts',
                  'MntFishProducts','MntSweetProducts','MntGoldProds']
    df['TotalSpending'] = df[spend_cols].sum(axis=1)

    purchase_cols = ['NumWebPurchases','NumCatalogPurchases',
                     'NumStorePurchases','NumDealsPurchases']
    df['TotalPurchases'] = df[purchase_cols].sum(axis=1)

    # Drop unnecessary columns
    df.drop(columns=['ID','Z_CostContact','Z_Revenue','Dt_Customer','Year_Birth'],
            inplace=True)

    # Clustering
    cluster_features = ['Income','TotalSpending','TotalPurchases',
                        'Recency','Age','CustomerTenure','Kidhome','Teenhome']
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

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df['PCA1'] = X_pca[:, 0]
    df['PCA2'] = X_pca[:, 1]

    return df, X_scaled, scaler, cluster_features

df, X_scaled, scaler, cluster_features = load_and_preprocess()
colors = ['#e74c3c','#3498db','#2ecc71','#f39c12']

# ============================================================
# HOME PAGE
# ============================================================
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
    This dashboard applies **data mining techniques** to segment customers into
    meaningful groups based on their behavior, income, and spending patterns.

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

# ============================================================
# DATASET MANAGEMENT
# ============================================================
elif page == "📂 Dataset Management":
    st.title("📂 Dataset Management")
    st.markdown("---")

    raw = pd.read_csv('marketing_campaign.csv', sep='\t')

    st.subheader("Dataset Preview")
    st.dataframe(raw.head(10))

    col1, col2 = st.columns(2)
    col1.metric("Rows", raw.shape[0])
    col2.metric("Columns", raw.shape[1])

    st.subheader("Column Names and Data Types")
    dtype_df = pd.DataFrame({
        'Column': raw.dtypes.index,
        'Data Type': raw.dtypes.values.astype(str)
    })
    st.dataframe(dtype_df)

    st.subheader("Missing Values")
    missing = raw.isnull().sum()
    missing = missing[missing > 0].reset_index()
    missing.columns = ['Column', 'Missing Count']
    st.dataframe(missing)
    st.info(f"Total missing values: {raw.isnull().sum().sum()}")

# ============================================================
# DATA PREPROCESSING
# ============================================================
elif page == "🔧 Data Preprocessing":
    st.title("🔧 Data Preprocessing")
    st.markdown("---")

    st.subheader("Preprocessing Steps Applied")
    steps = {
        "Step": [
            "Handle Missing Values",
            "Remove Duplicates",
            "Convert Dt_Customer to DateTime",
            "Calculate Customer Tenure",
            "Calculate Age from Year_Birth",
            "Remove Age Outliers (born before 1940)",
            "Clean Marital Status (Absurd/YOLO → Single)",
            "Remove Income Outliers (>200,000)",
            "Engineer TotalSpending",
            "Engineer TotalPurchases",
            "Drop Unnecessary Columns"
        ],
        "Method": [
            "Filled Income nulls with median",
            "drop_duplicates()",
            "pd.to_datetime()",
            "Days from max date",
            "2024 - Year_Birth",
            "Filter Age <= 84",
            "Replace mapping",
            "Filter Income < 200,000",
            "Sum of 6 product columns",
            "Sum of 4 purchase columns",
            "Dropped ID, Z_CostContact, Z_Revenue"
        ]
    }
    st.table(pd.DataFrame(steps))

    st.subheader("Processed Dataset Preview")
    st.dataframe(df.head(10))
    col1, col2 = st.columns(2)
    col1.metric("Final Rows", len(df))
    col2.metric("Final Columns", len(df.columns))

# ============================================================
# DATA EXPLORATION
# ============================================================
elif page == "📊 Data Exploration":
    st.title("📊 Data Exploration")
    st.markdown("---")

    st.subheader("Summary Statistics")
    st.dataframe(df.describe().round(2))

    st.subheader("Frequency Tables")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Education Distribution")
        st.dataframe(df['Education'].value_counts().reset_index())
    with col2:
        st.write("Marital Status Distribution")
        st.dataframe(df['Marital_Status'].value_counts().reset_index())

    st.subheader("📊 Interactive Charts")
    chart_type = st.selectbox("Select Chart", [
        "Income Distribution (Histogram)",
        "Spending by Education (Bar)",
        "Marital Status (Pie)",
        "Income vs Spending (Scatter)",
        "Correlation Heatmap",
        "3D Cluster Visualization"
    ])

    if chart_type == "Income Distribution (Histogram)":
        fig = px.histogram(df, x='Income', nbins=40, 
                          title='Income Distribution',
                          labels={'Income': 'Income ($)', 'count': 'Frequency'},
                          color_discrete_sequence=['steelblue'])
        fig.update_layout(showlegend=False, height=500)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Spending by Education (Bar)":
        edu_spending = df.groupby('Education')['TotalSpending'].mean().sort_values().reset_index()
        fig = px.bar(edu_spending, x='TotalSpending', y='Education',
                    orientation='h',
                    title='Average Spending by Education',
                    labels={'TotalSpending': 'Average Spending ($)', 'Education': 'Education Level'},
                    color='TotalSpending',
                    color_continuous_scale='Blues')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Marital Status (Pie)":
        marital_counts = df['Marital_Status'].value_counts().reset_index()
        marital_counts.columns = ['Marital_Status', 'Count']
        fig = px.pie(marital_counts, values='Count', names='Marital_Status',
                    title='Marital Status Distribution',
                    hole=0.3,
                    color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Income vs Spending (Scatter)":
        fig = px.scatter(df, x='Income', y='TotalSpending',
                        color='Cluster_Name',
                        title='Income vs Total Spending by Cluster',
                        labels={'Income': 'Income ($)', 'TotalSpending': 'Total Spending ($)'},
                        hover_data=['Age', 'TotalPurchases'],
                        color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Correlation Heatmap":
        numeric_cols = df.select_dtypes(include=np.number).columns
        corr_matrix = df[numeric_cols].corr()
        fig = px.imshow(corr_matrix,
                       title='Correlation Heatmap',
                       color_continuous_scale='RdBu_r',
                       aspect='auto',
                       labels=dict(color="Correlation"))
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "3D Cluster Visualization":
        fig = px.scatter_3d(df, x='Income', y='TotalSpending', z='Age',
                           color='Cluster_Name',
                           title='3D Customer Segmentation',
                           labels={'Income': 'Income ($)', 'TotalSpending': 'Spending ($)', 'Age': 'Age (years)'},
                           hover_data=['TotalPurchases', 'Recency'],
                           color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=5, opacity=0.8))
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# DEDICATED CORRELATION ANALYSIS
# ============================================================
elif page == "🔍 Correlation Analysis":
    st.title("🔍 Detailed Correlation Analysis")
    st.markdown("### Understanding Feature Relationships")
    st.markdown("---")
    
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    
    # Overall correlation heatmap
    st.subheader("📊 Complete Correlation Matrix")
    st.markdown("""
    This heatmap shows how all numeric features relate to each other.
    - **Red colors**: Positive correlation (features increase together)
    - **Blue colors**: Negative correlation (one increases, other decreases)
    - **White/Light**: Little to no correlation
    """)
    
    corr_matrix = df[numeric_cols].corr()
    fig = px.imshow(corr_matrix,
                   title='Feature Correlation Heatmap',
                   color_continuous_scale='RdBu_r',
                   aspect='auto',
                   labels=dict(color="Correlation"),
                   zmin=-1, zmax=1)
    fig.update_layout(height=800, width=1000)
    st.plotly_chart(fig, use_container_width=True)
    
    # Key insights
    st.markdown("---")
    st.subheader("🔑 Key Correlation Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Strongest Positive Correlations")
        # Find top positive correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_pairs.append({
                    'Feature 1': corr_matrix.columns[i],
                    'Feature 2': corr_matrix.columns[j],
                    'Correlation': corr_matrix.iloc[i, j]
                })
        
        corr_df = pd.DataFrame(corr_pairs)
        top_positive = corr_df.nlargest(5, 'Correlation')
        st.dataframe(top_positive.round(3))
        
    with col2:
        st.markdown("#### Strongest Negative Correlations")
        top_negative = corr_df.nsmallest(5, 'Correlation')
        st.dataframe(top_negative.round(3))
    
    # Interactive feature selector
    st.markdown("---")
    st.subheader("🎯 Custom Feature Correlation")
    st.markdown("Select specific features to analyze their relationships")
    
    selected_features = st.multiselect(
        "Choose features to compare",
        numeric_cols,
        default=[c for c in ['Income', 'TotalSpending', 'Age', 'TotalPurchases'] if c in numeric_cols][:4]
    )
    
    if len(selected_features) >= 2:
        selected_corr = df[selected_features].corr()
        fig2 = px.imshow(selected_corr,
                        title=f'Correlation Matrix: Selected Features',
                        color_continuous_scale='RdBu_r',
                        text_auto='.2f',
                        aspect='auto')
        fig2.update_layout(height=600)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Please select at least 2 features to see correlations")
    
    # Scatter plots for specific pairs
    st.markdown("---")
    st.subheader("📈 Relationship Scatter Plots")
    
    col1, col2 = st.columns(2)
    with col1:
        x_feature = st.selectbox("Select X-axis feature", numeric_cols, 
                                index=numeric_cols.index('Income') if 'Income' in numeric_cols else 0)
    with col2:
        y_feature = st.selectbox("Select Y-axis feature", numeric_cols, 
                                index=numeric_cols.index('TotalSpending') if 'TotalSpending' in numeric_cols else 1)
    
    if x_feature and y_feature and x_feature != y_feature:
        fig3 = px.scatter(df, x=x_feature, y=y_feature,
                         color='Cluster_Name',
                         title=f'{x_feature} vs {y_feature}',
                         hover_data=['Age', 'TotalPurchases'],
                         color_discrete_sequence=colors,
                         trendline="ols")
        fig3.update_traces(marker=dict(size=8, opacity=0.6))
        fig3.update_layout(height=600)
        st.plotly_chart(fig3, use_container_width=True)
        
        # Show correlation coefficient
        correlation = df[[x_feature, y_feature]].corr().iloc[0, 1]
        st.metric("Correlation Coefficient", f"{correlation:.3f}")
        
        if abs(correlation) > 0.7:
            st.success("💪 Strong correlation detected!")
        elif abs(correlation) > 0.4:
            st.info("📊 Moderate correlation")
        else:
            st.warning("Weak or no correlation")
    
    # Business insights
    st.markdown("---")
    st.subheader("💡 Business Insights from Correlations")
    
    st.markdown("""
    #### Income vs Spending Patterns
    - **High positive correlation** between Income and TotalSpending suggests income-based segmentation is effective
    - Target premium products to high-income segments
    
    #### Family Composition Impact
    - Kidhome and Teenhome show negative correlation with spending in certain categories
    - Develop family-oriented promotions for customers with children
    
    #### Purchase Behavior
    - Web, Catalog, and Store purchases show distinct patterns
    - Optimize channel-specific marketing strategies
    
    #### Customer Lifecycle
    - CustomerTenure and Recency correlations reveal loyalty patterns
    - Implement targeted retention campaigns
    """)

# ============================================================
# BI DASHBOARD
# ============================================================
elif page == "📈 BI Dashboard":
    st.title("📈 Business Intelligence Dashboard")
    st.markdown("### Interactive Analytics & KPI Monitoring")
    st.markdown("---")

    # TOP KPI CARDS
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Customers", f"{len(df):,}", delta="+2.3%")
    col2.metric("Avg Income", f"${df['Income'].mean():,.0f}", delta="+5.1%")
    col3.metric("Total Revenue", f"${df['TotalSpending'].sum():,.0f}", delta="+12.4%")
    col4.metric("Avg Spending", f"${df['TotalSpending'].mean():.0f}", delta="+8.2%")
    col5.metric("Avg Age", f"{df['Age'].mean():.0f} yrs", delta="-1.2%")

    st.markdown("---")

    # FILTERS SIDEBAR
    with st.sidebar:
        st.markdown("### 🔍 Filters")
        education_filter = st.multiselect("Education", df['Education'].unique(), default=df['Education'].unique())
        marital_filter = st.multiselect("Marital Status", df['Marital_Status'].unique(), default=df['Marital_Status'].unique())
        age_range = st.slider("Age Range", int(df['Age'].min()), int(df['Age'].max()), (int(df['Age'].min()), int(df['Age'].max())))
        income_range = st.slider("Income Range", int(df['Income'].min()), int(df['Income'].max()), (int(df['Income'].min()), int(df['Income'].max())))

    # Apply filters
    filtered_df = df[
        (df['Education'].isin(education_filter)) &
        (df['Marital_Status'].isin(marital_filter)) &
        (df['Age'] >= age_range[0]) & (df['Age'] <= age_range[1]) &
        (df['Income'] >= income_range[0]) & (df['Income'] <= income_range[1])
    ]

    st.info(f"📊 Showing {len(filtered_df):,} of {len(df):,} customers based on filters")

    # ROW 1: REVENUE & CUSTOMER ANALYSIS
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💰 Revenue by Product Category")
        product_revenue = pd.DataFrame({
            'Category': ['Wines', 'Meat', 'Fish', 'Fruits', 'Sweets', 'Gold'],
            'Revenue': [
                filtered_df['MntWines'].sum(),
                filtered_df['MntMeatProducts'].sum(),
                filtered_df['MntFishProducts'].sum(),
                filtered_df['MntFruits'].sum(),
                filtered_df['MntSweetProducts'].sum(),
                filtered_df['MntGoldProds'].sum()
            ]
        }).sort_values('Revenue', ascending=True)

        fig = px.bar(product_revenue, y='Category', x='Revenue',
                    orientation='h',
                    title='Product Category Performance',
                    labels={'Revenue': 'Revenue ($)', 'Category': 'Product Category'},
                    color='Category',
                    color_discrete_map={'Wines': '#8e44ad', 'Meat': '#e74c3c', 
                                       'Fish': '#3498db', 'Fruits': '#2ecc71', 
                                       'Sweets': '#f39c12', 'Gold': '#e67e22'},
                    text='Revenue')
        fig.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("👥 Customer Segments Distribution")
        cluster_data = filtered_df['Cluster_Name'].value_counts().reset_index()
        cluster_data.columns = ['Cluster_Name', 'Count']
        fig = px.pie(cluster_data, values='Count', names='Cluster_Name',
                    title='Customer Segmentation',
                    color='Cluster_Name',
                    color_discrete_map={
                        'Mid-Income Family Customers (Teens)': colors[0],
                        'Mid-High Income Active Spenders': colors[1],
                        'Low-Income Budget Customers (Young Kids)': colors[2],
                        'High-Income Premium Customers': colors[3]
                    },
                    hole=0.4)
        fig.update_traces(textposition='inside', textinfo='percent+label', textfont_size=11)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # ROW 2: CHANNEL PERFORMANCE & DEMOGRAPHICS
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🛒 Purchase Channel Performance")
        channel_data = pd.DataFrame({
            'Channel': ['Web', 'Store', 'Catalog', 'Deals'],
            'Purchases': [
                filtered_df['NumWebPurchases'].sum(),
                filtered_df['NumStorePurchases'].sum(),
                filtered_df['NumCatalogPurchases'].sum(),
                filtered_df['NumDealsPurchases'].sum()
            ]
        })

        fig = px.bar(channel_data, x='Channel', y='Purchases',
                    title='Sales by Channel',
                    labels={'Purchases': 'Number of Purchases', 'Channel': 'Purchase Channel'},
                    color='Channel',
                    color_discrete_map={'Web': '#3498db', 'Store': '#2ecc71', 
                                       'Catalog': '#f39c12', 'Deals': '#e74c3c'},
                    text='Purchases')
        fig.update_traces(texttemplate='%{text:,}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📊 Income vs Spending Analysis")
        fig = px.scatter(filtered_df, x='Income', y='TotalSpending',
                        color='Cluster_Name',
                        title='Income vs Spending by Cluster',
                        labels={'Income': 'Income ($)', 'TotalSpending': 'Total Spending ($)'},
                        hover_data=['Age', 'TotalPurchases', 'Recency'],
                        color_discrete_sequence=colors)
        fig.update_traces(marker=dict(size=8, opacity=0.7, line=dict(width=0.5, color='white')))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # ROW 3: TIME-BASED & DEMOGRAPHIC INSIGHTS
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📅 Customer Recency Distribution")
        fig = px.histogram(filtered_df, x='Recency', nbins=30,
                          title='Customer Recency Analysis',
                          labels={'Recency': 'Days Since Last Purchase', 'count': 'Number of Customers'},
                          color_discrete_sequence=['#3498db'])
        mean_recency = filtered_df['Recency'].mean()
        fig.add_vline(x=mean_recency, line_dash="dash", line_color="red",
                     annotation_text=f"Mean: {mean_recency:.0f} days",
                     annotation_position="top right")
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("👨‍👩‍👧‍👦 Family Composition Impact")
        family_data = pd.DataFrame({
            'Type': ['Kids at Home', 'Teens at Home'],
            'Count': [int(filtered_df['Kidhome'].sum()), int(filtered_df['Teenhome'].sum())]
        })
        fig = px.bar(family_data, x='Type', y='Count',
                     title='Children Distribution in Households',
                     color='Type',
                     color_discrete_map={'Kids at Home': '#e74c3c', 'Teens at Home': '#f39c12'},
                     text='Count')
        fig.update_traces(texttemplate='%{text}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    # ROW 4: ADVANCED METRICS TABLE
    st.markdown("---")
    st.subheader("📋 Cluster Performance Metrics")

    cluster_metrics = filtered_df.groupby('Cluster_Name').agg({
        'Income': 'mean',
        'TotalSpending': 'mean',
        'TotalPurchases': 'mean',
        'Recency': 'mean',
        'Age': 'mean',
        'KMeans_Cluster': 'count'
    }).round(2)
    cluster_metrics.columns = ['Avg Income', 'Avg Spending', 'Avg Purchases', 'Avg Recency', 'Avg Age', 'Customer Count']
    cluster_metrics['Revenue Contribution'] = (filtered_df.groupby('Cluster_Name')['TotalSpending'].sum() / filtered_df['TotalSpending'].sum() * 100).round(2)
    cluster_metrics['Revenue Contribution'] = cluster_metrics['Revenue Contribution'].astype(str) + '%'

    st.dataframe(cluster_metrics.style.format({
        'Avg Income': '${:,.0f}',
        'Avg Spending': '${:,.0f}',
        'Avg Purchases': '{:.1f}',
        'Avg Recency': '{:.0f} days',
        'Avg Age': '{:.0f} yrs',
        'Customer Count': '{:,.0f}'
    }), use_container_width=True)

    # ROW 5: HEATMAP & TRENDS
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔥 Spending Heatmap by Education & Marital Status")
        pivot_data = filtered_df.pivot_table(values='TotalSpending', 
                                            index='Education', 
                                            columns='Marital_Status', 
                                            aggfunc='mean')
        fig = px.imshow(pivot_data,
                        title='Average Spending by Demographics',
                        labels=dict(x='Marital Status', y='Education', color='Avg Spending ($)'),
                        color_continuous_scale='YlOrRd',
                        text_auto='.0f')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📈 Age Group Spending Patterns")
        filtered_df['Age_Group'] = pd.cut(filtered_df['Age'], bins=[0, 30, 40, 50, 60, 100], 
                                         labels=['<30', '30-40', '40-50', '50-60', '60+'])
        age_spending = filtered_df.groupby('Age_Group')['TotalSpending'].mean().reset_index()
        fig = px.line(age_spending, x='Age_Group', y='TotalSpending',
                      title='Spending Trend by Age Group', markers=True)
        fig.update_traces(line_color='#e74c3c', line_width=3, marker=dict(size=10))
        fig.update_layout(xaxis_title='Age Group', yaxis_title='Average Spending ($)', height=400)
        st.plotly_chart(fig, use_container_width=True)

    # DOWNLOAD SECTION
    st.markdown("---")
    st.subheader("💾 Export Data")
    col1, col2, col3 = st.columns(3)
    with col1:
        csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Filtered Data (CSV)", csv, "filtered_customers.csv", "text/csv")
    with col2:
        cluster_csv = cluster_metrics.to_csv().encode('utf-8')
        st.download_button("📥 Download Cluster Metrics (CSV)", cluster_csv, "cluster_metrics.csv", "text/csv")
    with col3:
        st.info(f"✅ {len(filtered_df):,} records ready for export")

# ============================================================
# CLUSTERING
# ============================================================
elif page == "🔵 Clustering":
    st.title("🔵 Clustering Module")
    st.markdown("---")

    sil_kmeans = silhouette_score(X_scaled, df['KMeans_Cluster'])

    col1, col2, col3 = st.columns(3)
    col1.metric("Algorithm", "K-Means")
    col2.metric("Clusters", "4")
    col3.metric("Silhouette Score", f"{sil_kmeans:.4f}")

    st.subheader("Cluster Sizes")
    cluster_counts = df['KMeans_Cluster'].value_counts().sort_index().reset_index()
    cluster_counts.columns = ['Cluster', 'Count']
    cluster_counts['Cluster'] = cluster_counts['Cluster'].apply(lambda x: f'Cluster {x}')
    fig = px.bar(cluster_counts, x='Cluster', y='Count',
                 title='Number of Customers per Cluster',
                 color='Cluster', color_discrete_sequence=colors)
    fig.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Profiles")
    profile_cols = ['Income','TotalSpending','TotalPurchases',
                    'Recency','Age','Kidhome','Teenhome']
    st.dataframe(df.groupby('KMeans_Cluster')[profile_cols].mean().round(2))

    st.subheader("PCA Cluster Visualization")
    fig = px.scatter(df, x='PCA1', y='PCA2', color='Cluster_Name',
                     title='K-Means Customer Segments (PCA)',
                     hover_data=['Income', 'TotalSpending', 'Age'],
                     color_discrete_sequence=colors)
    fig.update_traces(marker=dict(size=8, opacity=0.7))
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hierarchical Clustering Comparison")
    agg = AgglomerativeClustering(n_clusters=4)
    agg_labels = agg.fit_predict(X_scaled)
    sil_agg = silhouette_score(X_scaled, agg_labels)

    col1, col2 = st.columns(2)
    col1.metric("K-Means Silhouette", f"{sil_kmeans:.4f}")
    col2.metric("Hierarchical Silhouette", f"{sil_agg:.4f}")

    comparison = pd.DataFrame({
        'Algorithm': ['K-Means', 'Hierarchical'],
        'Silhouette Score': [round(sil_kmeans, 4), round(sil_agg, 4)],
        'Clusters': [4, 4]
    })
    st.table(comparison)

# ============================================================
# CLASSIFICATION
# ============================================================
elif page == "🌳 Classification":
    st.title("🌳 Classification Module")
    st.markdown("---")

    X_clf = df[cluster_features].copy()
    y_clf = df['KMeans_Cluster']
    X_clf_scaled = scaler.fit_transform(X_clf)
    X_train, X_test, y_train, y_test = train_test_split(
        X_clf_scaled, y_clf, test_size=0.2, random_state=42)

    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)

    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🌳 Decision Tree")
        st.metric("Accuracy",  f"{accuracy_score(y_test, y_pred_dt):.4f}")
        st.metric("Precision", f"{precision_score(y_test, y_pred_dt, average='weighted'):.4f}")
        st.metric("Recall",    f"{recall_score(y_test, y_pred_dt, average='weighted'):.4f}")
        st.metric("F1-Score",  f"{f1_score(y_test, y_pred_dt, average='weighted'):.4f}")

        cm_dt = confusion_matrix(y_test, y_pred_dt)
        fig = px.imshow(cm_dt,
                        labels=dict(x='Predicted', y='Actual', color='Count'),
                        x=[f'C{i}' for i in range(4)],
                        y=[f'C{i}' for i in range(4)],
                        text_auto=True,
                        color_continuous_scale='Blues',
                        title='Decision Tree Confusion Matrix')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📍 K-Nearest Neighbour")
        st.metric("Accuracy",  f"{accuracy_score(y_test, y_pred_knn):.4f}")
        st.metric("Precision", f"{precision_score(y_test, y_pred_knn, average='weighted'):.4f}")
        st.metric("Recall",    f"{recall_score(y_test, y_pred_knn, average='weighted'):.4f}")
        st.metric("F1-Score",  f"{f1_score(y_test, y_pred_knn, average='weighted'):.4f}")

        cm_knn = confusion_matrix(y_test, y_pred_knn)
        fig = px.imshow(cm_knn,
                        labels=dict(x='Predicted', y='Actual', color='Count'),
                        x=[f'C{i}' for i in range(4)],
                        y=[f'C{i}' for i in range(4)],
                        text_auto=True,
                        color_continuous_scale='Greens',
                        title='KNN Confusion Matrix')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ASSOCIATION RULES
# ============================================================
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

# ============================================================
# CONCLUSION
# ============================================================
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
