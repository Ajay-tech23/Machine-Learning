#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt 
import warnings 
warnings.filterwarnings('ignore')


# # LOGISTIC REGRESSION CLASSIFICATION ML ALGO 

# In[2]:


df=sns.load_dataset('titanic')


# In[3]:


df.head()


# In[4]:


df.shape


# In[5]:


df.info()


# In[6]:


df.describe()


# In[7]:


df.isnull().sum()


# In[8]:


df.drop(["deck", "embark_town", "alive", "class", "who", "adult_male"], axis=1, inplace=True)


# In[9]:


df["age"].fillna(df["age"].mean(), inplace=True)


# In[10]:


df.dropna(subset=["embarked"], inplace=True)


# In[11]:


df.info()


# In[12]:


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()


# In[13]:


df['sex'] = le.fit_transform(df['sex'])
df["embarked"] = le.fit_transform(df["embarked"]) # S=2, C=0, Q=1


# In[14]:


df = df.astype(int)


# In[15]:


df.head()


# In[16]:


X = df.drop("survived", axis=1)
y = df["survived"]


# In[17]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[18]:


from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train,y_train)


# In[19]:


y_pred = model.predict(X_test)


# In[20]:


y_pred


# In[21]:


y_test


# In[22]:


from sklearn.metrics import accuracy_score, confusion_matrix , classification_report


# In[23]:


accuracy_score(y_test,y_pred)


# In[24]:


confusion_matrix(y_test,y_pred)


# In[25]:


print(classification_report(y_test,y_pred))


# # KNN (K NEAREST NIGHOUBOR) CLASSIFICATION ML ALGO
# 

# In[26]:


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()


# In[27]:


X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)


# In[28]:


from sklearn.neighbors import KNeighborsClassifier


# In[29]:


knn_model = KNeighborsClassifier(n_neighbors= 5)
knn_model.fit(X_train_scaled,y_train)


# In[30]:


y_pred_knn = knn_model.predict(X_test_scaled)


# In[31]:


accuracy_score(y_test,y_pred_knn)


# In[32]:


confusion_matrix(y_test,y_pred_knn)


# In[33]:


print(classification_report(y_test,y_pred_knn))


# # NAIVE BAYES CLASSIFICATION ML ALGORITHEAM

# In[34]:


from sklearn.naive_bayes import GaussianNB


# In[35]:


model_NB = GaussianNB()


# In[36]:


model_NB.fit(X_train,y_train)


# In[37]:


y_pred_NB = model_NB.predict(X_test)


# In[38]:


y_pred_NB


# In[39]:


accuracy_score(y_test,y_pred_NB)


# In[40]:


confusion_matrix(y_test,y_pred_NB)


# In[41]:


print(classification_report(y_test,y_pred_NB))


# # DECISION TREE CLASSIFICATION ML ALGORITHEAM

# In[42]:


from sklearn.tree import DecisionTreeClassifier


# In[43]:


model_DT = DecisionTreeClassifier(random_state=42)


# In[44]:


model_DT.fit(X_train_scaled,y_train)


# In[45]:


y_pred_DT = model_DT.predict(X_test_scaled)


# In[46]:


y_pred_DT


# In[47]:


accuracy_score(y_test,y_pred_DT)


# In[48]:


confusion_matrix(y_test,y_pred_DT)


# In[49]:


print(classification_report(y_test,y_pred_DT))


# # SVM (SUPPORT VECTOR MACHINE) CLASSIFICATION ML ALGO

# In[50]:


from sklearn.svm import SVC


# In[51]:


model_svm = SVC(kernel = 'rbf')


# In[52]:


model_svm.fit(X_train_scaled, y_train)


# In[53]:


y_pred_svc = model_svm.predict(X_test_scaled)


# In[54]:


accuracy_score(y_test,y_pred_svc)


# In[55]:


confusion_matrix(y_test,y_pred_svc)


# In[56]:


print(classification_report(y_test,y_pred_svc))


# # Hence SVM is A Best Accuracy Model For Titenic Data

# In[57]:


df


# # CROSS VALIDATION

# In[59]:


X = df.drop('survived',axis = 1)
y = df['survived']


# In[60]:


from sklearn.model_selection import cross_val_score


# In[61]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# In[62]:


scores = cross_val_score(model_svm,X_scaled,y,cv = 5,scoring= 'accuracy')


# In[63]:


print(scores)


# In[64]:


print(scores.mean())


# In[ ]:




