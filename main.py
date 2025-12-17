import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Cargar dataset
df = pd.read_csv('data/dataset.csv')
print('Dimensión del dataset:', df.shape)

#LIMPIEZA DATOS
# Eliminar valores nulos
df = df.dropna()

# Verificar duplicados
print('\nFilas duplicadas después de limpieza:')
print(df.duplicated().sum())

df = df.drop_duplicates()

print('Dimensión después de limpieza:', df.shape)

#categoria m = 1 f = 0
lb =  LabelBinarizer()
df['genero'] = lb.fit_transform(df['genero'])

#separar variables
X =df.drop('aprobado', axis=1)
y = df['aprobado']

#evita dominio
scaler = StandardScaler()
X = scaler.fit_transform(X)

#train test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#learning
model = LogisticRegression()
model.fit(X_train, y_train)


#prediccion
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)

print('\resul modelo:')
print('Accuracy:',accuracy)
print('Presicion',precision)
print('reccal:',recall)
print('matriz confusion:\n',matrix)

#visualizar matriz
plt.matshow(matrix)
plt.colorbar()
plt.xlabel('Predicción')
plt.ylabel('Valor Real')
plt.show()