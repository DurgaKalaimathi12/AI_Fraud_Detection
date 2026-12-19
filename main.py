print ("Welcome to my AI Fraud Detection Project!!")

print ("Starting AI Engineer journey")

import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

target = "fraud.csv"
folder = "data/"


for f in os.listdir(folder):
    if f.lower() == target.lower():
        filepath = os.path.join(folder, f)
        break

df = pd.read_csv(filepath)

# print (df.shape)
# print (df["isFraud"].unique())
# print (df["isFraud"].value_counts(normalize=True) * 100)
# print (df.isnull().sum())
# print (df.duplicated().sum())

# sns.countplot(data= df, x= "isFraud")
# plt.title("Genuine vs Fraud transactions")
# plt.xlabel("0= Genuine, 1= Fraud")
# plt.ylabel ("Number of transactions")
# plt.show()

# sns.countplot (data = df[df["isFraud"] == 1],
#                x= "type")
# plt.title("Fraud transactions by type")
# plt.xlabel("Transaction Type")
# plt.ylabel("Number of Fraud Transactions")
# plt.show()

# sns.boxplot (data= df,
#              x = "isFraud",
#              y = "amount")
# plt.title ("Transaction Amount : Genuine vs Fraud")
# plt.xlabel ("0 = Genuine, 1 = Fraud")
# plt.ylabel ("Transaction Amount")
# plt.show()


X =  df [["step",
         "type",
         "amount",
         "oldbalanceOrg",
         "newbalanceOrig",
         "oldbalanceDest",
         "newbalanceDest"]]

Y = df ["isFraud"]

X_train, X_test, Y_train, Y_test = train_test_split (
    X,
    Y,
    test_size= 0.2,
    random_state= 42,
    stratify= Y
)
preprocessor = ColumnTransformer (
    transformers= [
        ("type", OneHotEncoder (handle_unknown= "ignore"), ["type"])
    ],
    remainder= "passthrough"
)
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform (X_test)

model = LogisticRegression (max_iter=1000)
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)

print(accuracy_score (Y_test, Y_pred))
print(confusion_matrix (Y_test, Y_pred))
print(classification_report(Y_test, Y_pred))

rf_model = RandomForestClassifier (
    n_estimators=100,
    random_state=42,
    n_jobs= -1
)
rf_model.fit(X_train, Y_train)
Y_rf_pred = rf_model.predict(X_test)

print (accuracy_score(Y_test, Y_rf_pred))
print (confusion_matrix(Y_test, Y_rf_pred))
print (classification_report(Y_test, Y_rf_pred))

dt_model = DecisionTreeClassifier (
    max_depth=10,
    random_state=42
)

dt_model.fit(X_train, Y_train)
Y_dt_pred = dt_model.predict(X_test)

print (accuracy_score(Y_test, Y_dt_pred))
print (confusion_matrix(Y_test, Y_dt_pred))
print (classification_report(Y_test, Y_dt_pred))