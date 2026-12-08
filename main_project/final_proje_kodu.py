import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


print("1. Veri Yükleniyor ve Hazırlanıyor...")
df = pd.read_csv('C:\\Users\\Yunus Emre\\OneDrive\\Masaüstü\\social_media_mental_health\\data\\mental_health_social_media_dataset.csv')

df = df.drop(['person_name', 'date'], axis=1)

le = LabelEncoder()
kategorik_sutunlar = ['gender', 'platform', 'mental_state']
for col in kategorik_sutunlar:
    df[col] = le.fit_transform(df[col])


X = df.drop('mental_state', axis=1)
y = df['mental_state']

print("2. Veri Normalize Ediliyor (Standard Scaler)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

sonuclar = []

def performans_hesapla(model_adi, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return [model_adi, acc, prec, rec, f1]


print("3. Modeller Eğitiliyor ve Test Ediliyor...")

# A) KNN Algoritması
k_degerleri = [3, 7, 11]
for k in k_degerleri:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    sonuclar.append(performans_hesapla(f"KNN (K={k})", y_test, y_pred))

# B) MLP (Multi Layer Perceptron)
# 1 Gizli Katman (32), 2 Gizli Katman (32,32), 3 Gizli Katman (32,32,32)
mlp_configs = [
    (32,),         
    (32, 32),       
    (32, 32, 32)    
]
layer_names = ["1 Katman (32)", "2 Katman (32,32)", "3 Katman (32,32,32)"]

for config, name in zip(mlp_configs, layer_names):
    mlp = MLPClassifier(hidden_layer_sizes=config, max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)
    sonuclar.append(performans_hesapla(f"MLP ({name})", y_test, y_pred))

# C) Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred = nb.predict(X_test)
sonuclar.append(performans_hesapla("Naive Bayes", y_test, y_pred))

sonuc_tablosu = pd.DataFrame(sonuclar, columns=["Model", "Accuracy", "Precision (P)", "Recall (R)", "F1-Score"])
sonuc_tablosu = sonuc_tablosu.sort_values(by="Accuracy", ascending=False)

print("\n--- MODEL KARŞILAŞTIRMA TABLOSU ---")
print(sonuc_tablosu.to_string(index=False))


sonuc_tablosu.to_csv("model_karsilastirma_sonuclari.csv", index=False)
print("\nSonuçlar 'model_karsilastirma_sonuclari.csv' dosyasına kaydedildi.")
