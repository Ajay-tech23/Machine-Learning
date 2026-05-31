#!/usr/bin/env python
# coding: utf-8

# In[1]:


from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


# In[2]:


df = sns.load_dataset('iris')


# In[3]:


df.head()


# In[4]:


X = df.drop('species', axis=1)
y = df['species']


# In[6]:


le = LabelEncoder()
y_encoded = le.fit_transform(y)


# In[7]:


X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)


# In[8]:


base_learners = [
    ('dt', DecisionTreeClassifier(random_state=42)),
    ('svc', SVC(probability=True, kernel='rbf', random_state=42)),
    ('lr', LogisticRegression(max_iter=1000))
]


# In[9]:


meta_learner = LogisticRegression(max_iter=1000)


# # Ensemble Learning Stacking

# In[10]:


stacking_clf = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_learner,
    cv=5
)


# In[11]:


stacking_clf.fit(X_train, y_train)


# In[12]:


y_pred = stacking_clf.predict(X_test)


# In[13]:


accuracy = accuracy_score(y_test, y_pred)


# In[14]:


accuracy


# # Ensemble Learning Bagging Random Forest

# In[15]:


from sklearn.ensemble import RandomForestClassifier


# In[16]:


rf_model = RandomForestClassifier(
    n_estimators=100,     # number of trees
    max_depth=None,       # let trees grow fully
    random_state=42,

)


# In[17]:


rf_model.fit(X_train,y_train)


# In[18]:


y_pred = rf_model.predict(X_test)


# In[20]:


accuracy = accuracy_score(y_test, y_pred)


# In[21]:


accuracy


# # Ensemble Learning Boosting XGboost , Addboost, gradientboosting

# In[24]:


from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier


# In[28]:


ada_model = AdaBoostClassifier(n_estimators=100, random_state=42)


# In[29]:


ada_model.fit(X_train,y_train)


# In[30]:


y_pred = ada_model.predict(X_test)


# In[31]:


accuracy


# In[32]:


gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)


# In[33]:


gb_model.fit(X_train,y_train)


# In[34]:


y_pred = gb_model.predict(X_test)


# In[35]:


accuracy = accuracy_score(y_test, y_pred)


# In[36]:


accuracy


# In[ ]:




