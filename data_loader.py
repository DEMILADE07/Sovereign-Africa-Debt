"""
Data processing and analysis functions for fiscal data dashboard
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

def load_data():
    """Load and clean fiscal data from Excel file"""
    file_path = "10Alytics Hackathon- Fiscal Data.xlsx"
    
    df = pd.read_excel(file_path, sheet_name=1)
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
    df['Year'] = pd.to_datetime(df['Time']).dt.year
    
    df['Indicator'] = df['Indicator'].str.strip()
    df['Indicator'] = df['Indicator'].replace({
        'GDP per Capita ': 'GDP per Capita',
        'GDP per capita': 'GDP per Capita',
        'Inflation Rate ': 'Inflation Rate'
    })
    
    df = df.drop_duplicates()
    df = df.dropna(subset=['Time', 'Amount', 'Country', 'Indicator'])
    
    return df

def get_budget_trends(df):
    """Get budget deficit/surplus trends"""
    budget_data = df[df['Indicator'] == 'Budget Deficit/Surplus'].copy()
    if len(budget_data) > 0:
        budget_trends = budget_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
        
        currency_info = budget_data.groupby('Country')['Currency'].first().reset_index()
        unit_info = budget_data.groupby('Country')['Unit'].first().reset_index()
        
        budget_trends = budget_trends.merge(currency_info, on='Country', how='left')
        budget_trends = budget_trends.merge(unit_info, on='Country', how='left')
        
        return budget_trends
    return pd.DataFrame()

def get_debt_trends(df):
    """Get government debt trends"""
    debt_data = df[df['Indicator'] == 'Government Debt'].copy()
    if len(debt_data) > 0:
        return debt_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
    return pd.DataFrame()

def get_fiscal_balance(df):
    """Get revenue vs expenditure data"""
    revenue_data = df[df['Indicator'] == 'Revenue'].copy()
    expenditure_data = df[df['Indicator'] == 'Expenditure'].copy()
    
    if len(revenue_data) > 0 and len(expenditure_data) > 0:
        revenue_trends = revenue_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
        revenue_trends.rename(columns={'Amount': 'Revenue'}, inplace=True)
        
        expenditure_trends = expenditure_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
        expenditure_trends.rename(columns={'Amount': 'Expenditure'}, inplace=True)
        
        fiscal_balance = pd.merge(revenue_trends, expenditure_trends, on=['Country', 'Year'], how='outer')
        fiscal_balance['Fiscal Balance'] = fiscal_balance['Revenue'] - fiscal_balance['Expenditure']
        return fiscal_balance.sort_values(['Country', 'Year'])
    return pd.DataFrame()

def get_gdp_fiscal_relationship(df):
    """Get GDP growth vs fiscal balance data"""
    gdp_data = df[df['Indicator'] == 'GDP Growth Rate'].copy()
    budget_data = df[df['Indicator'] == 'Budget Deficit/Surplus'].copy()
    
    if len(gdp_data) > 0 and len(budget_data) > 0:
        gdp_trends = gdp_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
        gdp_trends.rename(columns={'Amount': 'GDP_Growth'}, inplace=True)
        
        budget_trends = budget_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
        budget_trends.rename(columns={'Amount': 'Budget_Balance'}, inplace=True)
        
        return pd.merge(gdp_trends, budget_trends, on=['Country', 'Year'], how='inner')
    return pd.DataFrame()

def get_key_drivers(df):
    """Calculate correlations with budget deficit/surplus"""
    indicators_for_analysis = ['Budget Deficit/Surplus', 'GDP Growth Rate', 'Inflation Rate', 
                               'Revenue', 'Expenditure', 'Unemployment Rate', 'Government Debt']
    
    analysis_data = df[df['Indicator'].isin(indicators_for_analysis)].copy()
    
    if len(analysis_data) == 0:
        return {}
    
    pivot_data = analysis_data.pivot_table(
        index=['Country', 'Year'],
        columns='Indicator',
        values='Amount',
        aggfunc='mean'
    ).reset_index()
    
    correlations = {}
    if 'Budget Deficit/Surplus' in pivot_data.columns:
        for col in pivot_data.columns:
            if col not in ['Country', 'Year', 'Budget Deficit/Surplus']:
                corr = pivot_data[['Budget Deficit/Surplus', col]].corr().iloc[0, 1]
                if not pd.isna(corr):
                    correlations[col] = corr
    
    return dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

def get_forecasts(df):
    """Generate 3-year budget deficit/surplus forecasts using linear regression"""
    from sklearn.metrics import mean_absolute_error, r2_score
    
    budget_data = df[df['Indicator'] == 'Budget Deficit/Surplus'].copy()
    
    if len(budget_data) == 0:
        return pd.DataFrame()
    
    budget_model = budget_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
    budget_model = budget_model.sort_values(['Country', 'Year'])
    
    forecasts = []
    
    for country in budget_model['Country'].unique():
        country_data = budget_model[budget_model['Country'] == country].copy()
        
        if len(country_data) >= 5:
            X = country_data[['Year']].values
            y = country_data['Amount'].values
            
            model = LinearRegression()
            model.fit(X, y)
            
            y_pred = model.predict(X)
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            
            last_year = country_data['Year'].max()
            forecast_years = [2024, 2025, 2026]
            predictions = model.predict(np.array([[year] for year in forecast_years]))
            
            forecasts.append({
                'Country': country,
                'Latest Year': int(last_year),
                'Latest Deficit': float(country_data['Amount'].iloc[-1]),
                'Forecast 2024': float(predictions[0]),
                'Forecast 2025': float(predictions[1]),
                'Forecast 2026': float(predictions[2]),
                'Trend': 'Improving' if model.coef_[0] > 0 else 'Worsening',
                'R² Score': float(r2),
                'MAE': float(mae)
            })
    
    return pd.DataFrame(forecasts)

def get_sdg_data(df):
    """Get SDG-related data"""
    sdg_data = {}
    
    gdp_data = df[df['Indicator'] == 'GDP Growth Rate']
    if len(gdp_data) > 0:
        sdg_data['SDG 8'] = gdp_data.groupby('Country')['Amount'].mean().sort_values(ascending=False)
    
    health_data = df[df['Indicator'] == 'Health Expenditure']
    if len(health_data) > 0:
        sdg_data['SDG 3'] = health_data.groupby('Country')['Amount'].mean().sort_values(ascending=False)
    
    edu_data = df[df['Indicator'] == 'Education Expenditure']
    if len(edu_data) > 0:
        sdg_data['SDG 4'] = edu_data.groupby('Country')['Amount'].mean().sort_values(ascending=False)
    
    return sdg_data

def get_budget_summary(df):
    """Get budget deficit/surplus summary by country"""
    budget_data = df[df['Indicator'] == 'Budget Deficit/Surplus'].copy()
    if len(budget_data) > 0:
        summary = budget_data.groupby('Country')['Amount'].agg(['mean', 'min', 'max']).round(2)
        summary.columns = ['Average Deficit', 'Worst Deficit', 'Best Surplus']
        return summary.sort_values('Average Deficit')
    return pd.DataFrame()

def get_high_risk_countries(df):
    """Identify high-risk countries"""
    forecasts = get_forecasts(df)
    if len(forecasts) > 0:
        high_risk = forecasts[
            (forecasts['Latest Deficit'] < 0) & 
            (forecasts['Trend'] == 'Worsening')
        ].sort_values('Latest Deficit')
        return high_risk[['Country', 'Latest Deficit', 'Trend', 'Forecast 2026']]
    return pd.DataFrame()

def get_country_coverage(df):
    """Get information about which countries have which data"""
    all_countries = sorted(df['Country'].unique())
    budget_countries = sorted(df[df['Indicator'] == 'Budget Deficit/Surplus']['Country'].unique())
    missing_budget = sorted(set(all_countries) - set(budget_countries))
    
    return {
        'all_countries': all_countries,
        'total_countries': len(all_countries),
        'budget_countries': budget_countries,
        'budget_countries_count': len(budget_countries),
        'missing_budget': missing_budget,
        'missing_budget_count': len(missing_budget)
    }

def get_deficit_as_pct_gdp(df):
    """Calculate budget deficit as percentage of GDP for cross-country comparison"""
    budget_data = df[df['Indicator'] == 'Budget Deficit/Surplus'].copy()
    gdp_data = df[df['Indicator'].isin(['Nominal GDP', 'Real GDP'])].copy()
    
    if len(budget_data) == 0 or len(gdp_data) == 0:
        return pd.DataFrame()
    
    budget = budget_data.groupby(['Country', 'Year'])['Amount'].mean().reset_index()
    budget.columns = ['Country', 'Year', 'Deficit']
    
    gdp_nominal = gdp_data[gdp_data['Indicator'] == 'Nominal GDP'].groupby(['Country', 'Year'])['Amount'].mean().reset_index()
    gdp_real = gdp_data[gdp_data['Indicator'] == 'Real GDP'].groupby(['Country', 'Year'])['Amount'].mean().reset_index()
    gdp_nominal.columns = ['Country', 'Year', 'GDP']
    gdp_real.columns = ['Country', 'Year', 'GDP']
    
    gdp = pd.concat([gdp_nominal, gdp_real]).drop_duplicates(subset=['Country', 'Year'], keep='first')
    
    result = budget.merge(gdp, on=['Country', 'Year'], how='inner')
    result['Deficit_Pct_GDP'] = (result['Deficit'] / result['GDP']) * 100
    
    return result[['Country', 'Year', 'Deficit', 'GDP', 'Deficit_Pct_GDP']]


