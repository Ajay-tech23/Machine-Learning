#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np 
import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt 
import warnings 
warnings.filterwarnings('ignore')


# In[4]:


data=pd.read_csv(r'heart.csv')
data


# # EDA (Exploratory Data Analysis)

# In[5]:


data.shape


# In[6]:


data.columns


# In[7]:


data.info()


# In[8]:


data.describe()


# In[9]:


data.isnull().sum()


# In[10]:


data.duplicated().sum()


# In[11]:


data['HeartDisease'].value_counts().plot(kind="bar")


# In[12]:


data.isnull().sum()


# In[13]:


def plotting(var,num):
    plt.subplot(2,2,num)
    sns.histplot(data[var],kde = True)

plotting('Age',1)
plotting('RestingBP',2)
plotting('Cholesterol',3)
plotting('MaxHR',4)


plt.tight_layout()


# In[14]:


data["Cholesterol"].value_counts()


# In[15]:


ch_mean=data.loc[data["Cholesterol"]!=0,'Cholesterol'].mean()
ch_mean


# In[16]:


data['Cholesterol']=data['Cholesterol'].replace(0,ch_mean)
data['Cholesterol']=data['Cholesterol'].round(2)


# In[17]:


resting_bp_mean = data.loc[data['RestingBP'] != 0, 'RestingBP'].mean()

data['RestingBP'] = data['RestingBP'].replace(0, resting_bp_mean)

data['RestingBP'] = data['RestingBP'].round(2)


# In[18]:


def plotting(var,num):
    plt.subplot(2,2,num)
    sns.histplot(data[var],kde = True)

plotting('Age',1)
plotting('RestingBP',2)
plotting('Cholesterol',3)
plotting('MaxHR',4)


plt.tight_layout()


# In[19]:


sns.countplot(x = data['Sex'],hue = data['HeartDisease'])


# In[20]:


sns.countplot(x = data['ChestPainType'],hue = data['HeartDisease'])


# In[21]:


sns.countplot(x = data['FastingBS'],hue = data['HeartDisease'])


# In[22]:


sns.boxplot(x = 'HeartDisease', y = 'Cholesterol',data = data)


# In[23]:


sns.violinplot(x='HeartDisease', y='Age', data=data)


# In[24]:


sns.heatmap(data.corr(numeric_only=True), annot=True)


# # DATA CLEANING AND PREPROCESSING

# In[25]:


df_encode = pd.get_dummies(data,drop_first=True)
df_encode


# In[26]:


df_encode = df_encode.astype(int)
df_encode


# In[27]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


# In[30]:


X = df_encode.drop('HeartDisease', axis=1)
y = df_encode['HeartDisease']


# In[32]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42)


# In[33]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[34]:


models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM (RBF Kernel)": SVC(probability=True)
}


# In[35]:


results = []


# In[36]:


for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'F1 Score': round(f1, 4)
    })


# In[37]:


results


# In[38]:


import joblib
joblib.dump(models['KNN'],'KNN_heart.pkl')
joblib.dump(scaler,'scaler.pkl')
joblib.dump(X.columns.tolist(),'columns.pkl')


# In[ ]:




