#!/usr/bin/env python
# coding: utf-8

# # MODEL TUNING GRID_SEARCH_CV

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# In[3]:


df = sns.load_dataset('iris')
df.head()


# In[4]:


df['species'].unique()


# In[5]:


from sklearn.model_selection import train_test_split


# In[6]:


X = df.drop('species',axis = 1)
y = df['species']


# In[7]:


X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.33, random_state=42)


# In[8]:


from sklearn.neighbors import KNeighborsClassifier


# In[10]:


model_knn = KNeighborsClassifier(n_neighbors=13)


# In[11]:


model_knn.fit(X_train,y_train)


# In[12]:


model_knn.score(X_test,y_test)


# In[13]:


from sklearn.svm import SVC


# In[14]:


model_svm = SVC(gamma= 'auto')


# In[15]:


model_svm.fit(X_train,y_train)


# In[16]:


model_svm.score(X_test,y_test)


# # now lets use the grid search cv

# In[17]:


from sklearn.model_selection import GridSearchCV


# In[18]:


classifier = GridSearchCV((model_svm),{
    'C' : [1,10,20,30],
    'kernel' :['rbf','linear'],
},cv = 5,return_train_score = False)


# In[19]:


classifier.fit(X,y)


# In[20]:


classifier.cv_results_


# In[21]:


results = pd.DataFrame(classifier.cv_results_)
results


# In[22]:


results[['param_C','param_kernel','mean_test_score']]


# # Randomized Search CV

# In[23]:


from sklearn.model_selection import RandomizedSearchCV


# In[24]:


classifier_r = RandomizedSearchCV((model_svm),{
    'C' : [1,10,20,30],
    'kernel' :['rbf','linear'],
},n_iter = 4,cv = 5,return_train_score = False)



# In[26]:


classifier_r.fit(X,y)


# In[28]:


results = pd.DataFrame(classifier_r.cv_results_)
results


# In[29]:


results[['param_C','param_kernel','mean_test_score']]


# In[ ]:




