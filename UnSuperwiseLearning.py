#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# # CLUSTER ALGORITHEAM (K-MEANS CLUSTER)

# In[2]:


X, y_true = make_blobs(n_samples=500, centers=3, cluster_std=4, random_state=42)


# In[4]:


df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2'])
df


# In[5]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)


# In[10]:


inertia = []
K_range = range(1, 6)


# In[11]:


for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)


# In[ ]:




