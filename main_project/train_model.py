import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv('C:\\Users\\Yunus Emre\\OneDrive\\Masaüstü\\social_media_mental_health\\data\\temiz_veri.csv')

X = df.drop('mental_state', axis=1)
y = df['mental_state']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Eğitim seti boyutu:", X_train.shape)
print("Test seti boyutu:  ", X_test.shape)


print("\nModel eğitiliyor... Lütfen bekleyin.")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

basari = accuracy_score(y_test, y_pred)
print(f"\n--- MODEL BAŞARISI: %{basari * 100:.2f} ---")

print("\nDetaylı Rapor:")
print(classification_report(y_test, y_pred))

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=importance.values, y=importance.index, palette='viridis')
plt.title('Ruh Sağlığını En Çok Etkileyen Faktörler')
plt.xlabel('Önem Düzeyi')
plt.show()
