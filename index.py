import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import seaborn as sns
import streamlit as st

st.title("Student Performance Predection")
# Load the data

df=pd.read_csv("studentdata.csv")
# Data preview

st.write(df.head())
print(df.shape)
print(df.isnull().sum())
# Data encoding

le=LabelEncoder()
df["result"]=le.fit_transform(df["result"])
features=["studyHours","attendance","passcore","sleephours",]
# Scaling the data

df_scaled=df.copy()
scaler=StandardScaler()
df_scaled[features]=scaler.fit_transform(df[features])
x=df_scaled[features]
y=df_scaled["result"]
X_train,X_test,Y_train,Y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(X_train,Y_train)
y_pred=model.predict(X_test)
print("CLASSIFICATION MATRIX")
print(classification_report(Y_test,y_pred))
conf_matrix=confusion_matrix(Y_test,y_pred)

st.subheader("Confusion Matrix")
plt.figure(figsize=(6,4))
sns.heatmap(conf_matrix,annot=True,fmt="d",cmap="Blues",xticklabels=["fail","pass"],yticklabels=["fail","pass"])
plt.tight_layout()
st.pyplot(plt)

st.subheader("Taking input from users")
study_hours=st.number_input("enter study hours")
attendance=st.number_input("enter the attendance here>>>")
past_score=st.number_input("enter the past score here")
sleep_hours=st.number_input("enter the sleep hours here ")
if st.button("Predict"):
       user_input_df=pd.DataFrame([{'studyHours':study_hours,'attendance':attendance,'passcore':past_score,'sleephours':sleep_hours}]) 
       user_input_df=scaler.transform(user_input_df)
       prediction=model.predict(user_input_df)[0]
       if prediction==1:
        st.success("PASS")
       else:
         st.success("fail")
 
