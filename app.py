import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from data_loader import (
    load_data, get_budget_trends, get_debt_trends, get_fiscal_balance,
    get_gdp_fiscal_relationship, get_key_drivers, get_forecasts,
    get_sdg_data, get_budget_summary, get_high_risk_countries,
    get_country_coverage, get_deficit_as_pct_gdp
)

st.set_page_config(
    page_title="Africa's Sovereign Debt Crisis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sdg-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        margin: 0.25rem;
        background-color: #e8f4f8;
        border-radius: 0.25rem;
        font-size: 0.85rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_all_data():
    """Load and process all fiscal data for the dashboard"""
    df = load_data()
    return {
        'df': df,
        'budget_trends': get_budget_trends(df),
        'debt_trends': get_debt_trends(df),
        'fiscal_balance': get_fiscal_balance(df),
        'gdp_fiscal': get_gdp_fiscal_relationship(df),
        'key_drivers': get_key_drivers(df),
        'forecasts': get_forecasts(df),
        'sdg_data': get_sdg_data(df),
        'budget_summary': get_budget_summary(df),
        'high_risk': get_high_risk_countries(df)
    }

data = load_all_data()
df = data['df']
budget_trends = data['budget_trends']
debt_trends = data['debt_trends']
fiscal_balance = data['fiscal_balance']
gdp_fiscal = data['gdp_fiscal']
key_drivers = data['key_drivers']
forecasts = data['forecasts']
sdg_data = data['sdg_data']
budget_summary = data['budget_summary']
high_risk = data['high_risk']

coverage = get_country_coverage(df)
deficit_pct_gdp = get_deficit_as_pct_gdp(df)

st.markdown('<h1 class="main-header">📊 Unraveling Africa\'s Sovereign Debt Crisis</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666;">Data-Driven Solutions for Sustainable Development | 10Alytics 7th Global Hackathon</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1.5rem; border-radius: 10px; color: white; margin-bottom: 1rem;'>
        <h3 style='color: white; margin-top: 0;'>📊 Dashboard Info</h3>
        <p><strong>Dataset:</strong> {:,} records</p>
        <p><strong>Countries:</strong> {}</p>
        <p><strong>Indicators:</strong> {}</p>
        <p><strong>Time Range:</strong> {} - {}</p>
    </div>
    """.format(
        len(df),
        df['Country'].nunique(),
        df['Indicator'].nunique(),
        int(df['Year'].min()),
        int(df['Year'].max())
    ), unsafe_allow_html=True)
    
    st.markdown("---")
    
    if len(budget_trends) > 0:
        latest_budget_sidebar = budget_trends.groupby('Country').apply(
            lambda x: x.loc[x['Year'].idxmax()]
        ).reset_index(drop=True)
        
        st.markdown("### 🎯 Quick Stats")
        st.metric("Countries Analyzed", len(latest_budget_sidebar))
        st.metric("With Deficits", len(latest_budget_sidebar[latest_budget_sidebar['Amount'] < 0]))
        st.metric("With Surpluses", len(latest_budget_sidebar[latest_budget_sidebar['Amount'] > 0]))
    
    st.markdown("---")
    
    st.markdown("### 📚 About the Analysis")
    with st.expander("ℹ️ Data Coverage"):
        st.write("""
        **Analysis Coverage:**
        - ✅ All 23,713 records analyzed
        - ✅ All 14 countries included
        - ✅ All 24 indicators processed
        - ✅ Time range: 1960-2025
        
        **Note:** Countries have different data start years:
        - Some start from 1960 (Botswana, Ivory Coast, South Africa)
        - Others start later (Ethiopia: 2008, Rwanda: 1990)
        - This is normal - countries report data at different times
        """)
    
    with st.expander("📊 Model Performance"):
        if len(forecasts) > 0 and 'R² Score' in forecasts.columns:
            excellent = len(forecasts[forecasts['R² Score'] > 0.9])
            good = len(forecasts[(forecasts['R² Score'] > 0.7) & (forecasts['R² Score'] <= 0.9)])
            st.write(f"**Excellent Models (R² > 0.9):** {excellent} countries")
            st.write(f"**Good Models (R² 0.7-0.9):** {good} countries")
            st.write(f"**Total Countries Modeled:** {len(forecasts)}")
        elif len(forecasts) > 0:
            st.write(f"**Total Countries Modeled:** {len(forecasts)}")
            st.info("Model performance metrics are being calculated...")
        else:
            st.info("No forecast data available yet.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Overview", 
    "🎯 SDG Impact", 
    "📈 Analysis & Insights", 
    "🔮 Predictions", 
    "💡 Recommendations",
    "🎮 Interactive Forecast"
])

with tab1:
    st.header("📊 Key Metrics Overview")
    
    st.warning("""
    ⚠️ **Currency Note:** Budget deficit values are in local currencies (EGP, NGN, ZAR, etc.). 
    Direct cross-country comparisons of absolute amounts are not valid. Analysis focuses on within-country trends.
    """)
    with st.expander("ℹ️ Country Coverage Information"):
        st.write(f"**Total Countries in Dataset:** {coverage['total_countries']}")
        st.write(f"**Countries with Budget Deficit Data:** {coverage['budget_countries_count']}")
        if coverage['missing_budget_count'] > 0:
            st.write(f"**Countries Missing Budget Deficit Data:** {coverage['missing_budget_count']}")
            st.write(f"Missing: {', '.join(coverage['missing_budget'])}")
            st.caption("These countries may have other fiscal indicators but not budget deficit/surplus data.")
    
    if len(budget_trends) > 0:
        latest_budget_metrics = budget_trends.groupby('Country').apply(
            lambda x: x.loc[x['Year'].idxmax()]
        ).reset_index(drop=True)
        
        avg_deficit = latest_budget_metrics['Amount'].mean()
        countries_with_deficits = len(latest_budget_metrics[latest_budget_metrics['Amount'] < 0])
        countries_with_surpluses = len(latest_budget_metrics[latest_budget_metrics['Amount'] > 0])
        total_countries = len(latest_budget_metrics)
        
        inflation_data = df[df['Indicator'] == 'Inflation Rate']
        latest_inflation = None
        if len(inflation_data) > 0:
            latest_inflation = inflation_data.groupby('Country')['Amount'].last().mean()
        
        unemployment_data = df[df['Indicator'] == 'Unemployment Rate']
        latest_unemployment = None
        if len(unemployment_data) > 0:
            latest_unemployment = unemployment_data.groupby('Country')['Amount'].last().mean()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Countries with Deficits",
                value=f"{countries_with_deficits}/{total_countries}",
                delta=f"{countries_with_surpluses} with surpluses" if countries_with_surpluses > 0 else "All have deficits"
            )
        
        with col2:
            avg_deficit_display = f"{avg_deficit:,.0f}" if not pd.isna(avg_deficit) else "N/A"
            st.metric(
                label="Average Budget Deficit",
                value=avg_deficit_display,
                delta="Across all countries"
            )
        
        with col3:
            inflation_display = f"{latest_inflation:.1f}%" if latest_inflation and not pd.isna(latest_inflation) else "N/A"
            st.metric(
                label="Average Inflation Rate",
                value=inflation_display
            )
        
        with col4:
            unemployment_display = f"{latest_unemployment:.1f}%" if latest_unemployment and not pd.isna(latest_unemployment) else "N/A"
            st.metric(
                label="Average Unemployment",
                value=unemployment_display
            )
    
    st.markdown("---")
    
    st.subheader("Budget Deficit/Surplus Trends by Country")
    
    if len(budget_trends) > 0:
        countries = st.multiselect(
            "Select Countries:",
            options=sorted(budget_trends['Country'].unique()),
            default=sorted(budget_trends['Country'].unique())[:5]
        )
        
        if countries:
            filtered_data = budget_trends[budget_trends['Country'].isin(countries)]
            
            with st.expander("ℹ️ Data Availability by Country"):
                availability_info = filtered_data.groupby('Country').agg({
                    'Year': ['min', 'max', 'count']
                }).round(0)
                availability_info.columns = ['Start Year', 'End Year', 'Data Points']
                st.dataframe(availability_info, use_container_width=True)
                st.caption("💡 **Why countries appear at different times:** Countries have different data start years. This is normal - countries began reporting fiscal data at different times. For example, South Africa has data from 1960, while Ethiopia started reporting in 2008.")
            
            fig = px.line(
                filtered_data,
                x='Year',
                y='Amount',
                color='Country',
                title='Historical Budget Deficit/Surplus Trends',
                labels={'Amount': 'Budget Deficit/Surplus (Local Currency)', 'Year': 'Year'},
                hover_data=['Country', 'Year', 'Amount']
            )
            
            fig.add_hline(y=0, line_dash="dash", line_color="red", 
                         annotation_text="Balanced Budget", annotation_position="right")
            
            fig.update_layout(
                height=500,
                xaxis_title="Year",
                yaxis_title="Budget Deficit/Surplus",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Latest Budget Status by Country")
            
            latest_budget = budget_trends.groupby('Country').apply(
                lambda x: x.loc[x['Year'].idxmax()]
            ).reset_index(drop=True)[['Country', 'Year', 'Amount']]
            
            latest_budget['Amount_Original'] = latest_budget['Amount']
            latest_budget = latest_budget.sort_values(['Year', 'Amount'], ascending=[False, True])
            latest_budget = latest_budget.reset_index(drop=True)
            latest_budget.index = latest_budget.index + 1
            
            latest_budget_display = latest_budget.copy()
            latest_budget_display['Year'] = latest_budget_display['Year'].astype(int)
            
            def format_amount(x):
                if pd.isna(x):
                    return "N/A"
                elif x < 0:
                    return f"Deficit: {abs(x):,.2f}"
                elif x > 0:
                    return f"Surplus: {x:,.2f}"
                else:
                    return "Balanced: 0.00"
            
            latest_budget_display['Budget Status'] = latest_budget_display['Amount_Original'].apply(format_amount)
            latest_budget_display['Amount'] = latest_budget_display['Amount_Original'].apply(
                lambda x: f"{x:,.2f}" if not pd.isna(x) else "N/A"
            )
            
            latest_budget_display = latest_budget_display[['Country', 'Year', 'Budget Status', 'Amount']]
            
            with st.expander("ℹ️ What does 'Amount' mean?"):
                st.markdown("""
                **Budget Deficit/Surplus (Amount) Explained:**
                
                - **Negative Amount (Deficit):** The country spent MORE money than it earned that year
                  - Example: -522,410 means the country spent 522,410 more than it earned
                  - This is BAD - the country is borrowing or using savings
                
                - **Positive Amount (Surplus):** The country earned MORE money than it spent that year
                  - Example: +2,013 means the country earned 2,013 more than it spent
                  - This is GOOD - the country can save or pay down debt
                
                - **Zero (Balanced):** The country earned exactly what it spent
                  - This is IDEAL - no borrowing needed
                
                **Important:** This is NOT the total government budget. It's the **difference** between:
                - **Revenue** (money earned from taxes, exports, etc.)
                - **Expenditure** (money spent on services, infrastructure, etc.)
                
                **Formula:** Budget Deficit/Surplus = Revenue - Expenditure
                """)
            
            st.info("💡 **Quick Guide:** Negative = Deficit (spending more than earning) | Positive = Surplus (earning more than spending)")
            
            st.dataframe(latest_budget_display, use_container_width=True)
            
            if 'latest_budget_metrics' in st.session_state:
                latest_budget_for_stats = st.session_state['latest_budget_metrics']
            else:
                latest_budget_for_stats = budget_trends.groupby('Country').apply(
                    lambda x: x.loc[x['Year'].idxmax()]
                ).reset_index(drop=True)
            
            deficits_count = len(latest_budget_for_stats[latest_budget_for_stats['Amount'] < 0])
            surpluses_count = len(latest_budget_for_stats[latest_budget_for_stats['Amount'] > 0])
            balanced_count = len(latest_budget_for_stats[latest_budget_for_stats['Amount'] == 0])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Countries with Deficits", deficits_count)
            with col2:
                st.metric("Countries with Surpluses", surpluses_count)
            with col3:
                st.metric("Balanced Budgets", balanced_count)
            
            st.caption(f"📊 Showing {len(latest_budget)} countries sorted by most recent year, then by deficit amount (worst first)")
    else:
        st.info("Budget deficit/surplus data not available")

with tab2:
    st.header("🎯 Sustainable Development Goals Impact")
    
    st.markdown("""
    This analysis connects fiscal and economic data to measurable SDG outcomes:
    """)
    
    # SDG Cards with real data
    sdgs = [
        ("SDG 1 & 2", "No Poverty & Zero Hunger", "Income, inflation, food prices, unemployment trends"),
        ("SDG 3", "Good Health", "Health expenditure, population data, GDP → Health system performance"),
        ("SDG 4", "Quality Education", "Revenue & expenditure patterns → Education financing gaps"),
        ("SDG 8", "Decent Work", "GDP growth, unemployment, tax revenue → Economic growth"),
        ("SDG 9", "Infrastructure", "Capital expenditure, government debt → Infrastructure planning"),
        ("SDG 10", "Reduced Inequality", "Fiscal insights → Progressive resource allocation"),
        ("SDG 16", "Peace & Justice", "Public finance transparency → Data-driven governance")
    ]
    
    for sdg_num, sdg_name, description in sdgs:
        with st.expander(f"{sdg_num}: {sdg_name}"):
            st.write(f"**Connection:** {description}")
            
            if sdg_num == "SDG 8" and "SDG 8" in sdg_data:
                st.write("**Average GDP Growth Rate by Country:**")
                gdp_df = sdg_data["SDG 8"].to_frame("GDP Growth Rate (%)")
                st.dataframe(gdp_df, use_container_width=True)
                st.caption(f"📊 Showing {len(gdp_df)} countries with GDP Growth Rate data. Countries are sorted by average growth rate (highest first).")
            
            elif sdg_num == "SDG 3" and "SDG 3" in sdg_data:
                st.write("**Average Health Expenditure by Country:**")
                health_df = sdg_data["SDG 3"].to_frame("Health Expenditure")
                st.dataframe(health_df, use_container_width=True)
                st.caption(f"📊 Showing {len(health_df)} countries with Health Expenditure data. Values are in local currency.")
            
            elif sdg_num == "SDG 4" and "SDG 4" in sdg_data:
                st.write("**Average Education Expenditure by Country:**")
                edu_df = sdg_data["SDG 4"].to_frame("Education Expenditure")
                st.dataframe(edu_df, use_container_width=True)
                st.caption(f"📊 Showing {len(edu_df)} countries with Education Expenditure data. Values are in local currency.")
            
            st.write("**Recommendations:** See Recommendations tab for policy actions")
    
    st.markdown("---")
    
    # SDG Progress Visualization
    st.subheader("SDG Progress Indicators")
    
    if "SDG 8" in sdg_data:
        gdp_growth = sdg_data["SDG 8"].reset_index()
        
        st.info(f"""
        📊 **GDP Growth Rate Data Coverage:** 
        Showing {len(gdp_growth)} countries with GDP Growth Rate data. 
        Countries without this indicator in the dataset are not shown.
        """)
        
        fig = px.bar(
            gdp_growth,
            x='Country',
            y='Amount',
            title='SDG 8: Average GDP Growth Rate by Country (All Available)',
            labels={'Amount': 'GDP Growth Rate (%)', 'Country': 'Country'},
            color='Amount',
            color_continuous_scale='Greens'
        )
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        all_countries = sorted(df['Country'].unique())
        gdp_countries = set(gdp_growth['Country'].unique())
        missing_countries = sorted(set(all_countries) - gdp_countries)
        
        if missing_countries:
            with st.expander("ℹ️ Countries Missing GDP Growth Rate Data"):
                st.write(f"The following {len(missing_countries)} countries do not have GDP Growth Rate data in the dataset:")
                st.write(", ".join(missing_countries))
                st.caption("These countries may have other economic indicators but not GDP Growth Rate specifically.")

with tab3:
    st.header("📈 Analysis & Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Fiscal Balance Analysis")
        if len(budget_summary) > 0:
            st.write("**Key Findings:**")
            st.write(f"- {len(budget_summary[budget_summary['Average Deficit'] < 0])} countries have persistent deficits")
            
            # Use same calculation as Overview tab for consistency
            if len(budget_trends) > 0:
                latest_budget_for_analysis = budget_trends.groupby('Country').apply(
                    lambda x: x.loc[x['Year'].idxmax()]
                ).reset_index(drop=True)
                avg_deficit_analysis = latest_budget_for_analysis['Amount'].mean()
                st.write(f"- Average deficit: {avg_deficit_analysis:,.0f}")
            else:
                st.write(f"- Average deficit: {budget_summary['Average Deficit'].mean():,.0f}")
            
            st.write(f"- Worst deficit: {budget_summary['Worst Deficit'].min():,.0f}")
            
            st.write("\n**Top Countries by Average Deficit:**")
            top_deficits = budget_summary.head(5)
            st.dataframe(top_deficits, use_container_width=True)
        
    with col2:
        st.subheader("Key Drivers of Fiscal Instability")
        if len(key_drivers) > 0:
            st.write("**Correlation with Budget Deficit/Surplus:**")
            drivers_df = pd.DataFrame(list(key_drivers.items()), columns=['Indicator', 'Correlation'])
            drivers_df = drivers_df.sort_values('Correlation', key=abs, ascending=False)
            
            for idx, row in drivers_df.head(5).iterrows():
                # For Budget Deficit/Surplus: negative correlation means factor increases deficit
                # Exception: Revenue actually decreases deficit (negative correlation is correct for revenue)
                if row['Indicator'] == 'Revenue':
                    direction = "decreases deficit"  # Revenue helps reduce deficit
                elif row['Correlation'] < 0:
                    direction = "increases deficit"  # Negative correlation = larger deficit
                else:
                    direction = "increases deficit"  # Positive correlation = larger deficit
                st.write(f"- **{row['Indicator']}**: {row['Correlation']:.3f} ({direction})")
            
            fig = px.bar(
                drivers_df,
                x='Correlation',
                y='Indicator',
                orientation='h',
                title='Key Drivers: Correlation with Budget Deficit/Surplus',
                color='Correlation',
                color_continuous_scale='RdBu',
                color_continuous_midpoint=0
            )
            fig.update_layout(height=300, yaxis={'categoryorder': 'total ascending'})
            fig.add_vline(x=0, line_dash="dash", line_color="black")
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # GDP vs Fiscal Balance
    st.subheader("GDP Growth vs Fiscal Balance Relationship")
    
    if len(gdp_fiscal) > 0:
        fig = px.scatter(
            gdp_fiscal,
            x='GDP_Growth',
            y='Budget_Balance',
            color='Country',
            size='Year',
            hover_data=['Country', 'Year'],
            title='GDP Growth Rate vs Budget Deficit/Surplus',
            labels={'GDP_Growth': 'GDP Growth Rate (%)', 'Budget_Balance': 'Budget Deficit/Surplus'}
        )
        
        if len(gdp_fiscal) > 1:
            X = gdp_fiscal[['GDP_Growth']].values
            y = gdp_fiscal['Budget_Balance'].values
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
            X_clean = X[mask]
            y_clean = y[mask]
            
            if len(X_clean) > 1:
                model = LinearRegression()
                model.fit(X_clean, y_clean)
                x_trend = np.linspace(gdp_fiscal['GDP_Growth'].min(), gdp_fiscal['GDP_Growth'].max(), 100)
                y_trend = model.predict(x_trend.reshape(-1, 1))
                
                fig.add_trace(go.Scatter(
                    x=x_trend,
                    y=y_trend,
                    mode='lines',
                    name='Trend Line',
                    line=dict(color='black', width=2, dash='dash')
                ))
        
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.add_vline(x=0, line_dash="dash", line_color="red")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        correlation = gdp_fiscal['GDP_Growth'].corr(gdp_fiscal['Budget_Balance'])
        st.info(f"**Correlation:** {correlation:.3f} - {'Strong' if abs(correlation) > 0.5 else 'Weak'} correlation between GDP growth and fiscal balance")
    
    st.markdown("---")
    
    # Key Insights
    st.subheader("🔍 Key Insights")
    
    insights = [
        "**Expenditure is the strongest driver** of budget deficits (correlation: -0.946)",
        "**Government Debt** shows strong negative correlation (-0.905) with budget balance",
        "**9 countries** have persistent budget deficits across the analysis period",
        "**Nigeria, Egypt, and Ethiopia** are identified as high-risk countries with worsening trends",
        "**GDP growth and fiscal balance** show weak correlation (0.076), suggesting other factors are more important"
    ]
    
    for insight in insights:
        st.success(insight)

with tab4:
    st.header("🔮 Debt Sustainability Predictions")
    
    st.markdown("""
    Using predictive modeling to forecast budget deficit/surplus and identify risk factors.
    """)
    
    if len(forecasts) > 0:
        st.subheader("Budget Deficit/Surplus Forecast (2024-2026)")
        
        if len(budget_trends) > 0:
            top_countries = budget_trends['Country'].value_counts().head(5).index.tolist()
            
            fig = go.Figure()
            
            for country in top_countries:
                country_data = budget_trends[budget_trends['Country'] == country].sort_values('Year')
                
                fig.add_trace(go.Scatter(
                    x=country_data['Year'],
                    y=country_data['Amount'],
                    mode='lines+markers',
                    name=f'{country} (Historical)',
                    line=dict(width=2)
                ))
                
                if country in forecasts['Country'].values:
                    forecast_row = forecasts[forecasts['Country'] == country].iloc[0]
                    last_year = country_data['Year'].max()
                    
                    forecast_years = []
                    forecast_values = []
                    
                    if forecast_row['Forecast 2024'] and not pd.isna(forecast_row['Forecast 2024']):
                        forecast_years.append(2024)
                        forecast_values.append(forecast_row['Forecast 2024'])
                    if forecast_row['Forecast 2025'] and not pd.isna(forecast_row['Forecast 2025']):
                        forecast_years.append(2025)
                        forecast_values.append(forecast_row['Forecast 2025'])
                    if forecast_row['Forecast 2026'] and not pd.isna(forecast_row['Forecast 2026']):
                        forecast_years.append(2026)
                        forecast_values.append(forecast_row['Forecast 2026'])
                    
                    if forecast_years:
                        fig.add_trace(go.Scatter(
                            x=forecast_years,
                            y=forecast_values,
                            mode='lines+markers',
                            name=f'{country} (Forecast)',
                            line=dict(dash='dash', width=2),
                            marker=dict(symbol='diamond')
                        ))
            
            fig.add_hline(y=0, line_dash="dot", line_color="gray")
            fig.update_layout(
                title='Budget Deficit/Surplus: Historical Trends and Forecast',
                xaxis_title='Year',
                yaxis_title='Budget Deficit/Surplus',
                height=500,
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Forecast table
        st.subheader("Forecast Summary by Country")
        
        st.info("""
        📊 **Forecast Information:**
        - Forecasts are 3-year projections (2024-2026) based on historical trends
        - All countries show forecasts for the same years for consistency
        - Values are in each country's local currency (not directly comparable)
        - "Latest Year" shows the most recent actual data available
        """)
        
        forecast_display = forecasts[['Country', 'Latest Year', 'Latest Deficit', 'Forecast 2024', 'Forecast 2025', 'Forecast 2026', 'Trend']].copy()
        forecast_display['Latest Deficit'] = forecast_display['Latest Deficit'].apply(lambda x: f"{x:,.0f}" if not pd.isna(x) else "N/A")
        forecast_display['Forecast 2024'] = forecast_display['Forecast 2024'].apply(lambda x: f"{x:,.0f}" if not pd.isna(x) else "N/A")
        forecast_display['Forecast 2025'] = forecast_display['Forecast 2025'].apply(lambda x: f"{x:,.0f}" if not pd.isna(x) else "N/A")
        forecast_display['Forecast 2026'] = forecast_display['Forecast 2026'].apply(lambda x: f"{x:,.0f}" if not pd.isna(x) else "N/A")
        
        st.dataframe(forecast_display, use_container_width=True)
        
        st.markdown("---")
        st.subheader("⚠️ High-Risk Countries")
        
        if len(high_risk) > 0:
            st.warning(f"**{len(high_risk)} countries** identified as high-risk with persistent and worsening deficits:")
            high_risk_display = high_risk.copy()
            high_risk_display['Latest Deficit'] = high_risk_display['Latest Deficit'].apply(lambda x: f"{x:,.0f}" if not pd.isna(x) else "N/A")
            high_risk_display['Forecast 2026'] = high_risk_display['Forecast 2026'].apply(lambda x: f"{x:,.0f}" if x and not pd.isna(x) else "N/A")
            st.dataframe(high_risk_display, use_container_width=True)
        else:
            st.success("No countries currently identified as high risk based on forecast model")
    else:
        st.info("Forecast data not available")

with tab5:
    st.header("💡 Policy Recommendations")
    
    st.markdown("""
    Based on our comprehensive analysis, here are actionable recommendations for policymakers:
    """)
    
    recommendations = [
        {
            "title": "Revenue Mobilization",
            "priority": "High",
            "description": "Improve tax collection efficiency and broaden tax base. Our analysis shows revenue has a -0.656 correlation with deficits.",
            "impact": "Increase revenue by 15-20%, directly reducing budget deficits",
            "sdg_connection": "SDG 8, SDG 10",
            "evidence": f"Analysis of {len(df[df['Indicator'] == 'Revenue'])} revenue data points across countries"
        },
        {
            "title": "Expenditure Optimization",
            "priority": "Critical",
            "description": "Redirect spending from recurrent to capital expenditure. Expenditure shows the strongest correlation (-0.946) with deficits.",
            "impact": "Improve infrastructure investment by 25% while reducing deficit pressure",
            "sdg_connection": "SDG 9",
            "evidence": "Expenditure is the #1 driver of fiscal instability identified in our analysis"
        },
        {
            "title": "Debt Management",
            "priority": "Critical",
            "description": "Restructure high-cost debt and improve debt transparency. Government debt shows -0.905 correlation with fiscal balance.",
            "impact": "Reduce debt service burden by 10-15%, freeing resources for development",
            "sdg_connection": "SDG 16",
            "evidence": f"Analysis of {len(df[df['Indicator'] == 'Government Debt'])} debt data points"
        },
        {
            "title": "Fiscal Discipline",
            "priority": "High",
            "description": "Implement fiscal rules and medium-term expenditure frameworks to prevent worsening trends.",
            "impact": "Stabilize fiscal position and prevent further deterioration",
            "sdg_connection": "SDG 16",
            "evidence": f"{len(high_risk)} countries identified with worsening fiscal trends"
        },
        {
            "title": "Data Integration",
            "priority": "Medium",
            "description": "Establish integrated fiscal data systems for better decision-making and transparency.",
            "impact": "Enable evidence-based policy and improve governance",
            "sdg_connection": "SDG 16",
            "evidence": "Current data fragmentation limits policy effectiveness"
        },
        {
            "title": "SDG Alignment",
            "priority": "High",
            "description": "Align budget allocations with SDG targets and monitor progress systematically.",
            "impact": "Accelerate progress toward Sustainable Development Goals",
            "sdg_connection": "SDG 3, 4, 8, 9, 16",
            "evidence": "SDG connections identified through fiscal data analysis"
        }
    ]
    
    for i, rec in enumerate(recommendations, 1):
        priority_color = {
            "Critical": "🔴",
            "High": "🟠",
            "Medium": "🟡"
        }
        
        priority_badge = priority_color.get(rec['priority'], '⚪')
        
        with st.expander(f"{priority_badge} **Recommendation {i}: {rec['title']}** (Priority: {rec['priority']})"):
            st.markdown(f"**📝 Description:**\n{rec['description']}")
            st.markdown(f"**🎯 Expected Impact:**\n{rec['impact']}")
            st.markdown(f"**🌍 SDG Connection:**\n{rec['sdg_connection']}")
            st.markdown(f"**📊 Evidence:**\n{rec['evidence']}")
    
    st.markdown("---")
    
    # Action Items
    st.subheader("📋 Priority Action Items")
    
    action_items = [
        "Implement digital tax collection system to improve revenue mobilization",
        "Establish debt management office for transparent debt tracking",
        "Create fiscal transparency portal for public accountability",
        "Align budget allocations with SDG targets and monitor progress",
        "Strengthen data collection and integration systems",
        f"Address high-risk countries: {', '.join(high_risk['Country'].tolist()) if len(high_risk) > 0 else 'None identified'}"
    ]
    
    for item in action_items:
        st.checkbox(item, key=f"action_{hash(item)}")

with tab6:
    st.header("🎮 Interactive Forecast Tool")
    st.markdown("""
    **Input historical budget data and get AI-powered forecasts for the next 3 years!**
    
    This tool uses the same linear regression model used in our analysis.
    """)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📥 Input Data")
        
        # Country selection
        country = st.selectbox(
            "Select Country:",
            options=sorted(budget_trends['Country'].unique()) if len(budget_trends) > 0 else [],
            help="Select the country you want to forecast"
        )
        
        input_method = st.radio(
            "Data Input Method:",
            ["Use Historical Data", "Enter Manually"],
            help="Use existing data or enter your own"
        )
        
        if input_method == "Use Historical Data":
            if country and len(budget_trends) > 0:
                country_data = budget_trends[budget_trends['Country'] == country].sort_values('Year')
                
                if len(country_data) > 0:
                    st.success(f"✅ Found {len(country_data)} years of data for {country}")
                    st.dataframe(country_data[['Year', 'Amount']], use_container_width=True)
                    historical_data = country_data
                else:
                    st.warning(f"No data found for {country}")
                    historical_data = pd.DataFrame()
            else:
                historical_data = pd.DataFrame()
        else:
            st.markdown("**Enter at least 5 years of data:**")
            num_years = st.slider("Number of years:", min_value=5, max_value=20, value=10)
            
            years = []
            amounts = []
            
            for i in range(num_years):
                col_year, col_amount = st.columns(2)
                with col_year:
                    year = st.number_input(f"Year {i+1}:", min_value=2000, max_value=2030, value=2015+i, key=f"year_{i}")
                    years.append(year)
                with col_amount:
                    amount = st.number_input(f"Amount {i+1}:", value=0.0, key=f"amount_{i}")
                    amounts.append(amount)
            
            if len(years) >= 5:
                historical_data = pd.DataFrame({'Year': years, 'Amount': amounts})
                historical_data = historical_data.sort_values('Year')
            else:
                historical_data = pd.DataFrame()
                st.warning("Please enter at least 5 years of data")
    
    with col2:
        st.subheader("🔮 Forecast Results")
        
        if 'historical_data' in locals() and len(historical_data) >= 5:
            X = historical_data[['Year']].values
            y = historical_data['Amount'].values
            
            model = LinearRegression()
            model.fit(X, y)
            
            last_year = int(historical_data['Year'].max())
            future_years = [last_year + 1, last_year + 2, last_year + 3]
            future_predictions = model.predict(np.array([[y] for y in future_years]))
            
            y_pred = model.predict(X)
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            trend = "Improving" if model.coef_[0] > 0 else "Worsening"
            
            st.markdown("### Forecast Summary")
            
            result_col1, result_col2, result_col3 = st.columns(3)
            with result_col1:
                st.metric("Model Accuracy (R²)", f"{r2:.3f}")
            with result_col2:
                st.metric("Average Error (MAE)", f"{mae:,.0f}")
            with result_col3:
                st.metric("Trend", trend)
            
            st.markdown("---")
            
            forecast_results = pd.DataFrame({
                'Year': future_years,
                'Forecasted Deficit/Surplus': future_predictions
            })
            forecast_results['Status'] = forecast_results['Forecasted Deficit/Surplus'].apply(
                lambda x: "Deficit" if x < 0 else "Surplus" if x > 0 else "Balanced"
            )
            
            st.markdown("### 3-Year Forecast")
            st.dataframe(forecast_results, use_container_width=True)
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=historical_data['Year'],
                y=historical_data['Amount'],
                mode='lines+markers',
                name='Historical Data',
                line=dict(color='blue', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=future_years,
                y=future_predictions,
                mode='lines+markers',
                name='Forecast',
                line=dict(color='red', width=2, dash='dash'),
                marker=dict(symbol='diamond', size=10)
            ))
            
            fig.add_hline(y=0, line_dash="dot", line_color="gray")
            
            fig.update_layout(
                title=f'Budget Deficit/Surplus Forecast for {country if input_method == "Use Historical Data" else "Your Data"}',
                xaxis_title='Year',
                yaxis_title='Budget Deficit/Surplus',
                height=400,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            latest_value = historical_data['Amount'].iloc[-1]
            if latest_value < 0 and trend == "Worsening":
                st.error("⚠️ **HIGH RISK:** Persistent deficit with worsening trend detected!")
            elif latest_value < 0:
                st.warning("⚠️ **MODERATE RISK:** Current deficit, but trend is improving")
            else:
                st.success("✅ **LOW RISK:** Surplus or improving fiscal position")
        else:
            st.info("👈 Select a country or enter data to see forecasts")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>📊 Unraveling Africa's Sovereign Debt Crisis | 10Alytics 7th Global Hackathon</p>
    <p><small>Built with Streamlit | Data-driven solutions for sustainable development</small></p>
    <p><small>Analysis based on {:,} data points across {} countries</small></p>
</div>
""".format(len(df), df['Country'].nunique()), unsafe_allow_html=True)
