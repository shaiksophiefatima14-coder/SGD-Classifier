# SGD-Classifier
## AIM:
To write a program to predict the type of species of the Iris flower using the SGD Classifier.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import Required Libraries

2. Load and View the Dataset

3. Drop Unnecessary Columns

4. Convert Categorical Columns to category Type

5. Convert Categories to Numeric Codes

6. Separate Features (X) and Target (y)

7. Initialize Model Parameters (Weights)

8. Define the Sigmoid Function

9. Define the Loss (Cost) Function

10. Implement Gradient Descent

11. Define Prediction Function

12. Make Predictions and Compute Accuracy

13. Predict for New Students


## Program:
```
/*
Program to implement the prediction of iris species using SGD Classifier.
Developed by: Shaik Sophie Fatima
RegisterNumber:212224043002
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
iris=load_iris()
df=pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target']=iris.target
print(df.head())
X = df.drop('target',axis=1)
y=df['target']
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
sgd_clf=SGDClassifier(max_iter=1000, tol=1e-3)
sgd_clf.fit(X_train,y_train)
y_pred=sgd_clf.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print(f"Accuracy: {accuracy:.3f}")
cm=confusion_matrix(y_test,y_pred)
print("Confusion Matrix:")
print(cm)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt='d', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

```

## Output:
<img width="780" height="842" alt="Screenshot 2026-08-06 111744" src="https://github.com/user-attachments/assets/54805d53-eb39-4765-8823-671d59440e5a" />
<img width="692" height="302" alt="Screenshot 2026-08-06 111752" src="https://github.com/user-attachments/assets/3b5aa48b-f7ea-4242-8797-7afe1de00406" />
<img width="212" height="117" alt="Screenshot 2026-08-06 111758" src="https://github.com/user-attachments/assets/63bc7907-3915-472f-b348-55fdb71cc3f0" />
<img width="398" height="28" alt="Screenshot 2026-08-06 111801" src="https://github.com/user-attachments/assets/c05c75cb-cc99-47fd-9f09-22e87f1d5ae4" />
<img width="632" height="498" alt="Screenshot 2026-08-06 111805" src="https://github.com/user-attachments/assets/5719939c-03ef-49c1-bd74-63762ad5fa67" />
<img width="597" height="590" alt="Screenshot 2026-08-06 111811" src="https://github.com/user-attachments/assets/b42561f4-4666-45f0-9c87-5199708fdb63" />
<img width="597" height="590" alt="Screenshot 2026-08-06 111811" src="https://github.com/user-attachments/assets/0b6c9abf-29ef-4e6f-a24c-c88a6a3bd98b" />

## Result:
Thus, the program to implement the prediction of the Iris species using SGD Classifier is written and verified using Python programming.
