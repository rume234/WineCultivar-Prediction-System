import pandas as pd
import joblib
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load Dataset
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['cultivar'] = data.target

# 2. Feature Selection (6 features as required)
# We choose features that usually have high correlation with the wine class
selected = ['alcohol', 'flavanoids', 'color_intensity', 'hue', 'od280/od315_of_diluted_wines', 'proline']
X = df[selected]
y = df['cultivar']

# 3. Preprocessing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# MANDATORY: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Model (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Evaluation
print(classification_report(y_test, model.predict(X_test_scaled)))

# 6. Save Files
import os
if not os.path.exists('model'): os.makedirs('model')
joblib.dump(model, 'model/wine_cultivar_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')