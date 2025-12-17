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
