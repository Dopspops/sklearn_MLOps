import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report


diabetes_df = pd.read_csv('MLOps\sklearn_MLOps\diabetes.csv')

# print(diabetes_df.head())
# print(diabetes_df.info())

# Separar data
X = diabetes_df.drop('Outcome', axis=1) 
y = diabetes_df['Outcome']

# Iniciamos scaler junto con X (features)
scaler = StandardScaler()
scaler.fit(X)

# Transformamos nuestros features
X_scaled = scaler.transform(X.values)

# print(X_scaled[0])

# Separamos nuestro data en testeo y practica
X_train_scaled, X_test_scaled, y_train, y_test = train_test_split(
    X_scaled,
    y,
    train_size=.7,
    random_state=25
)

# print(f"Train size: {round(len(X_train_scaled) / len(X) * 100)}%\n Test size: {round(len(X_test_scaled) / len(X) * 100)}%")

# Iniciar modelo
ada_boost_model = AdaBoostClassifier()

ada_boost_model.fit(X_train_scaled, y_train)


# Entrenar modelo 
ada_boost_pred = ada_boost_model.predict(X_test_scaled)


# Reporte
print("Reporte AdaBoostClasifier: \n", classification_report(y_test,ada_boost_pred))