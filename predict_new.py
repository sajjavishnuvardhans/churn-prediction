import pandas as pd
import joblib
import sys

def add_features(df):
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['tenure_group'] = pd.cut(df['tenure'], bins=[-1,12,24,48,100], labels=['0-1yr','1-2yr','2-4yr','4yr+'])
    df['spend_per_month'] = df['TotalCharges'] / (df['tenure']+1)
    services = ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    df['count_services'] = (df[services]=='Yes').sum(axis=1)
    df['is_month_to_month'] = (df['Contract']=='Month-to-month').astype(int)
    df['charge_diff'] = df['MonthlyCharges'] - df['spend_per_month']
    return df

input_file = sys.argv[1] if len(sys.argv) > 1 else 'new_customers.csv'
model = joblib.load('churn_model.pkl')
threshold = joblib.load('threshold.pkl')

df = pd.read_csv(input_file)
customer_ids = df['customerID'] if 'customerID' in df.columns else range(len(df))
df = add_features(df)
X = df.drop(columns=[c for c in ['Churn','customerID'] if c in df.columns])

prob = model.predict_proba(X)[:,1]
pred = (prob >= threshold).astype(int)

out = pd.DataFrame({
    'customerID': customer_ids,
    'churn_probability': prob.round(3),
    'churn_prediction': ['Yes' if p==1 else 'No' for p in pred]
})
out.to_csv('predictions.csv', index=False)
print(out.head())
print(f"Saved predictions.csv - {len(out)} rows")