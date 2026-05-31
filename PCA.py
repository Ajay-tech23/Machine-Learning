#!/usr/bin/env python
# coding: utf-8

# # PRINCIPAL COMPONENT ANALYSIS

# # used in dimensional reducation

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# In[2]:


X, y = make_blobs(n_samples=500, n_features=5, centers=3, cluster_std=1.5, random_state=42)


# In[4]:


X


# In[5]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled


# In[7]:


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
X_pca


# In[8]:


df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
df_pca['label'] = y


# In[9]:


sns.scatterplot(data=df_pca, x='PC1', y='PC2', hue='label', palette='Set2')


# In[ ]:




