import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

table = pd.read_csv("credit_data.csv")
X = table[["income", "debt", "delay", "requested_loan"]]
Y = table["label"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)

print(f"The accuracy is {accuracy_score(Y_test, Y_pred)}")
print(f"The precision is {precision_score(Y_test, Y_pred)}")
print(f"The recall is {recall_score(Y_test, Y_pred)}")
print(f"The f1 score is {f1_score(Y_test, Y_pred)}")