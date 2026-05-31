#!/usr/bin/env python
# coding: utf-8

# In[4]:


import numpy as np
import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')


# In[5]:


df=pd.read_csv(r'insurance.csv')
df


# # EDA (Exploratory Data Analysis)

# In[6]:


df.shape


# In[7]:


df.head()


# In[8]:


df.info()


# In[9]:


df.describe()


# In[10]:


df.isnull().sum()


# In[11]:


df.columns


# In[12]:


numeric_colums=['age',  'bmi', 'children',  'charges']
for i in numeric_colums:
    plt.figure(figsize=(6,4))
    sns.histplot(df[i],kde=True,bins=20)


# In[13]:


sns.countplot(x=df['children'])


# In[14]:


sns.countplot(x=df['sex'])


# In[15]:


sns.countplot(x=df['smoker'])


# In[16]:


for i in numeric_colums:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[i])


# In[17]:


plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),annot=True)


# # DATA CLEANING AND PREPROCESSING

# In[18]:


df_cleaned=df.copy()


# In[19]:


df_cleaned.head()


# In[20]:


df_cleaned.shape


# In[21]:


df_cleaned.drop_duplicates(inplace=True)


# In[22]:


df_cleaned.shape


# In[23]:


df_cleaned.isnull().sum()


# In[24]:


df_cleaned.dtypes


# In[25]:


df_cleaned['sex'].value_counts()


# In[26]:


df_cleaned['sex']=df_cleaned['sex'].map({"male":0,"female":1})


# In[27]:


df_cleaned.head()


# In[28]:


df_cleaned['smoker']=df_cleaned['smoker'].map({"yes":1,"no":0})


# In[29]:


df_cleaned.head()


# In[30]:


df_cleaned.rename(columns={
    'sex' :'is_female',
    'smoker': 'is_smoker'
                          },inplace = True)


# In[31]:


df_cleaned.head()


# In[32]:


df_cleaned['region'].value_counts()


# In[33]:


df_cleaned=pd.get_dummies(df_cleaned,columns=['region'],drop_first=True)


# In[34]:


df_cleaned.head()


# In[35]:


df_cleaned=df_cleaned.astype(int)


# In[36]:


df_cleaned


# # Feature Engineering and Extraction

# In[37]:


sns.histplot(x=df['bmi'])


# In[38]:


df_cleaned['bmi_category'] = pd.cut(
    df_cleaned['bmi'],
    bins=[0, 18.5, 24.9, 29.9, float('inf')],
    labels=['Underweight', 'Normal', 'Overweight', 'Obese']
)


# In[39]:


df_cleaned


# In[40]:


df_cleaned=pd.get_dummies(df_cleaned,columns=['bmi_category'],drop_first=True)


# In[41]:


df_cleaned


# In[42]:


df_cleaned=df_cleaned.astype(int)


# In[43]:


df_cleaned


# In[44]:


df_cleaned.columns


# In[45]:


# SCALING


# In[46]:


from sklearn.preprocessing import StandardScaler
cols = ['age','bmi','children']
scaler = StandardScaler()

df_cleaned[cols] = scaler.fit_transform(df_cleaned[cols])


# In[47]:


df_cleaned.head()


# In[48]:


from scipy.stats import pearsonr

# ----------------------------------
# Pearson Correlation Calculation
# ----------------------------------

# List of features to check against target
selected_features = [
    'age', 'bmi', 'children', 'is_female', 'is_smoker',
    'region_northwest', 'region_southeast', 'region_southwest',
    'bmi_category_Normal', 'bmi_category_Overweight', 'bmi_category_Obese'
]

correlations = {
    feature: pearsonr(df_cleaned[feature], df_cleaned['charges'])[0]
    for feature in selected_features
}
correlation_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Pearson Correlation'])
correlation_df.sort_values(by='Pearson Correlation', ascending=False)


# In[49]:


cat_features = [
    'is_female', 'is_smoker',
    'region_northwest', 'region_southeast', 'region_southwest',
    'bmi_category_Normal', 'bmi_category_Overweight', 'bmi_category_Obese'
]


# In[50]:


from scipy.stats import chi2_contingency
import pandas as pd

alpha = 0.05

df_cleaned['charges_bin'] = pd.qcut(df_cleaned['charges'], q=4, labels=False)
chi2_results = {}

for col in cat_features:
    contingency = pd.crosstab(df_cleaned[col], df_cleaned['charges_bin'])
    chi2_stat, p_val, _, _ = chi2_contingency(contingency)
    decision = 'Reject Null (Keep Feature)' if p_val < alpha else 'Accept Null (Drop Feature)'
    chi2_results[col] = {
        'chi2_statistic': chi2_stat,
        'p_value': p_val,
        'Decision': decision
    }

chi2_df = pd.DataFrame(chi2_results).T
chi2_df = chi2_df.sort_values(by='p_value')
chi2_df


# In[51]:


final_df = df_cleaned[['age', 'is_female', 'bmi', 'children', 'is_smoker', 'charges','region_southeast','bmi_category_Obese']]


# In[52]:


final_df


# START FROM DAY 2 

# # TRAIN_TEST_SPLIT
# 

# In[53]:


from sklearn.model_selection import train_test_split


# In[55]:


x=final_df.drop('charges',axis=1)
y=final_df['charges']


# In[60]:


X_train, X_test, y_train, y_test = train_test_split(
x, y, test_size=0.20, random_state=42)


# In[62]:


from sklearn.linear_model import LinearRegression


# In[64]:


model = LinearRegression()
model.fit(X_train,y_train)


# In[65]:


y_pred = model.predict(X_test)


# In[66]:


from sklearn.metrics import r2_score

r2 = r2_score(y_test,y_pred)
r2
n = X_test.shape[0]
p = X_test.shape[1]
adjusted_r2 = 1 - ((1- r2) * (n-1) / (n - p - 1))
adjusted_r2


# In[ ]:




