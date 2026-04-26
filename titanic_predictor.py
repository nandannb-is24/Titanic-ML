import pandas as pd
from sklearn import preprocessing 
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

le=preprocessing.LabelEncoder()


data = pd.read_csv(r"C:\Users\Nandan\Desktop\DSA\Kaggle\data\train.csv")
test = pd.read_csv(r"C:\Users\Nandan\Desktop\DSA\Kaggle\data\test.csv")

def clean(data):
    data=data.drop(["Ticket","Cabin","Name","PassengerId"],axis=1)

    cols=["SibSp","Parch","Fare","Age"]
    for col in cols:
        data[col].fillna(data[col].median(),inplace=True)
    
    data.Embarked.fillna("U",inplace=True)
    return data

test_ids=test["PassengerId"]

data=clean(data)
test=clean(test)


cols=["Sex","Embarked"]

for col in cols:
    data[col]=le.fit_transform(data[col])
    test[col]=le.fit_transform(test[col])
    print(le.classes_)

y=data["Survived"]
x = data.drop(columns=["Survived"])

x_train, x_val, y_train, y_val=train_test_split(x,y,test_size=0.2,random_state=42)

clf=LogisticRegression(random_state=0,max_iter=1000).fit(x_train,y_train)

predictions=clf.predict(x_val)

print(accuracy_score(y_val,predictions))

submission_preds=clf.predict(test)

df=pd.DataFrame({"PassengerId":test_ids.values,"Survived":submission_preds})

df.to_csv("submission.csv")
