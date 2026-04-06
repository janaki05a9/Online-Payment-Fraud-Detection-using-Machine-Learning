import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def clean_csv(input_file, output_file):
    clean_rows = []
    with open(input_file, "r") as f:
        header = f.readline()
        clean_rows.append(header) 
        for line in f:
            
            parts = line.strip().split(",")
            
            while len(parts) >= 11:
                clean_rows.append(",".join(parts[:11]) + "\n")
                parts = parts[11:]
    with open(output_file, "w") as f:
        f.writelines(clean_rows)


input_csv = "PS_20174392719_1491204439457_log.csv"
clean_csv_file = "cleaned.csv"
clean_csv(input_csv, clean_csv_file)


df = pd.read_csv(clean_csv_file)


df = df[['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
         'oldbalanceDest', 'newbalanceDest', 'isFraud']]


df['type'] = df['type'].map({'CASH_IN':1, 'CASH_OUT':2, 'DEBIT':3, 'PAYMENT':4, 'TRANSFER':5})


df = df.dropna()


X = df.drop('isFraud', axis=1)
y = df['isFraud']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


joblib.dump(model, 'fraud_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print(" Model training completed and saved as fraud_model.pkl")
