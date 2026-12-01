from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,cross_val_score,StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,precision_score,recall_score,f1_score
import time

data=load_breast_cancer()
X,y=data.data,data.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model_pipeline=Pipeline([('scaler',StandardScaler()),('classifier',LogisticRegression(max_iter=1000,random_state=42))])

model_pipeline.fit(X_train,y_train)
y_pred=model_pipeline.predict(X_test)



# print("Accuracy:",accuracy_score(y_test,y_pred))
# print("Precision:",precision_score(y_test,y_pred))
# print("Recall:",recall_score(y_test,y_pred))
# print("F1 Score:",f1_score(y_test,y_pred))
# print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred))
# print("Classification Report:\n",classification_report(y_test,y_pred,target_names=data.target_names))

# cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
# scores=cross_val_score(model_pipeline,X,y,cv=cv,scoring='accuracy')

# for k in (5, 10):
#     cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

#     start = time.perf_counter()
#     scores = cross_val_score(model_pipeline, X, y, cv=cv, scoring='accuracy')
#     elapsed = time.perf_counter() - start

#     print(f"\n--- {k}-Fold CV ---")
#     print("Score per fold:", [round(s, 4) for s in scores])
#     print("Mean CV Score:", round(scores.mean(), 4))
#     print("Standard Deviation of CV Score:", round(scores.std(), 4))
#     print(f"Computation Time: {elapsed:.4f} seconds")

