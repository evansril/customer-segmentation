# Add this section to app.py after the Data Exploration section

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
        default=['Income', 'TotalSpending', 'Age', 'TotalPurchases']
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
        x_feature = st.selectbox("Select X-axis feature", numeric_cols, index=numeric_cols.index('Income'))
    with col2:
        y_feature = st.selectbox("Select Y-axis feature", numeric_cols, index=numeric_cols.index('TotalSpending'))
    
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
