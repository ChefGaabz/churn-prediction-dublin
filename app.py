import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Lendo os dados
df = pd.read_csv("data/telco.csv")

# 2. Limpeza Crítica: TotalCharges veio como texto, mudamos para número
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# 3. Mudando o Alvo: Churn de 'Yes/No' para 1 e 0
df['Churn'] = df['Churn'].replace({'Yes': 1, 'No': 0})

# Tiramos o ID (que não serve para prever nada) e o Churn (que é a resposta)
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']

# Transformamos colunas de texto (como 'InternetService') em colunas de 0 e 1
X = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Continuando o código anterior...

# A BATEDEIRA (Pipeline)
# Aqui o processo é automático e seguro
kb_pipeline = Pipeline([
    # 1. Tapa-buracos: Se faltar 'TotalCharges', ele coloca a mediana
    ('imputer', SimpleImputer(strategy='median')), 
    
    # 2. Régua: Coloca Idade, Meses e Euros na mesma escala
    ('scaler', StandardScaler()), 
    
    # 3. O Cérebro: Modelo que aprende a lógica do Churn
    ('model', LogisticRegression(class_weight='balanced'))
])

# TREINAMENTO
# O modelo estuda os dados de treino
kb_pipeline.fit(X_train, y_train)

# PREVISÃO
# O modelo tenta adivinhar os dados que ele nunca viu (Teste)
previsoes = kb_pipeline.predict(X_test)

# Gerando o relatório de performance
print("Relatório de Performance do Modelo:")
print(classification_report(y_test, previsoes))

import joblib

# Salvando a batedeira completa
joblib.dump(kb_pipeline, 'modelo_churn_v1.pkl')

print("Modelo v1 salvo com sucesso!")