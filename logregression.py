#!/usr/bin/env python
# coding: utf-8

# In[76]:


import numpy as np
import pandas as pd
from statsmodels.formula.api import logit
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import math


# In[14]:


log_df = pd.read_csv('churn_clean.csv')


# In[15]:


log_df.describe()


# In[16]:


#create a variable called duplicates and check under customer_id. Keep false as in keep duplicates to be
#marked as true
duplicates = log_df[log_df.duplicated(subset=['Customer_id'], keep=False)]
print(duplicates)


# In[17]:


#create a field called del columns to signify which we want to delete. all non binary ones.
del_columns = ['CaseOrder','Customer_id','Interaction', 'UID', 'City', 'State', 'County', 'Zip', 'Lat', 'Lng', 'Population', 'Area','Job',
               'TimeZone','Children','Age','Income','Outage_sec_perweek','Email','Contacts','Yearly_equip_failure','Tenure',
               'Bandwidth_GB_Year','MonthlyCharge','Marital','Contract', 'InternetService','PaymentMethod','Item1',
              'Item2','Item3', 'Item4','Item5', 'Item6', 'Item7', 'Item8']

new_df_del = log_df.drop(columns = del_columns, inplace = True)


# In[18]:


print(log_df.columns)


# In[21]:


#create a map
mapping = {'Yes': 1, 'No': 0}

#choose the columns
convert_df_yes_no = ['Churn', 'Techie', 'Port_modem', 'Tablet', 'Phone',
       'Multiple', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
       'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaperlessBilling']

# Use replace() function to replace values in each column
log_df[convert_df_yes_no] = log_df[convert_df_yes_no].replace(mapping)


# In[25]:


unique_genders = log_df['Gender'].unique()
print(unique_genders)

print((log_df['Gender'] == 'Nonbinary').sum())


# In[26]:


log_df.drop(log_df[log_df['Gender'] == 'Nonbinary'].index, inplace=True)


# In[27]:


print((log_df['Gender'] == 'Nonbinary').sum())


# In[34]:


# Define mapping for converting gender values
mapping = {'Male': 1, 'Female': 0}

# List of columns containing gender values to be converted
convert_df_gender = ['Gender']

# Use replace() function to replace values in each column
log_df[convert_df_gender] = log_df[convert_df_gender].replace(mapping)


# In[29]:


null_vals = log_df.isnull().sum()
print(null_vals)


# In[30]:


summary_stats = log_df.describe(include='all')
print(summary_stats)


# In[80]:


log_df.to_csv('logistic_df_clean.csv')


# In[36]:


plt.hist(x = "Gender", data = log_df)
plt.title('Gender')
plt.show()


# In[37]:


plt.hist(x = "Churn", data = log_df)
plt.title('Churn')
plt.show()


# In[38]:


plt.hist(x = "Techie", data = log_df)
plt.title('Techie')
plt.show()


# In[39]:


plt.hist(x = "Port_modem", data = log_df)
plt.title('Port_modem')
plt.show()


# In[40]:


plt.hist(x = "Tablet", data = log_df)
plt.title('Tablet')
plt.show()


# In[41]:


plt.hist(x = "Phone", data = log_df)
plt.title('Phone')
plt.show()


# In[42]:


plt.hist(x = "Multiple", data = log_df)
plt.title('Multiple')
plt.show()


# In[43]:


plt.hist(x = "OnlineSecurity", data = log_df)
plt.title('OnlineSecurity')
plt.show()


# In[44]:


plt.hist(x = "OnlineBackup", data = log_df)
plt.title('OnlineBackup')
plt.show()


# In[45]:


plt.hist(x = "DeviceProtection", data = log_df)
plt.title('DeviceProtection')
plt.show()


# In[46]:


plt.hist(x = "TechSupport", data = log_df)
plt.title('TechSupport')
plt.show()


# In[47]:


plt.hist(x = "StreamingTV", data = log_df)
plt.title('StreamingTV')
plt.show()


# In[48]:


plt.hist(x = "StreamingMovies", data = log_df)
plt.title('StreamingMovies')
plt.show()


# In[49]:


plt.hist(x = "PaperlessBilling", data = log_df)
plt.title('PaperlessBilling')
plt.show()


# In[51]:


sns.countplot(x='Churn', hue='Gender', data=log_df)
plt.title('Churn and Gender')
plt.show()


# In[53]:


sns.countplot(x='Churn', hue='Techie', data=log_df)
plt.title('Churn and Techie')
plt.show()


# In[54]:


sns.countplot(x='Churn', hue='Port_modem', data=log_df)
plt.title('Churn and Port Modem')
plt.show()


# In[55]:


sns.countplot(x='Churn', hue='Tablet', data=log_df)
plt.title('Churn and Tablet')
plt.show()


# In[56]:


sns.countplot(x='Churn', hue='Phone', data=log_df)
plt.title('Churn and Phone')
plt.show()


# In[57]:


sns.countplot(x='Churn', hue='Multiple', data=log_df)
plt.title('Churn and Multiple')
plt.show()


# In[58]:


sns.countplot(x='Churn', hue='OnlineSecurity', data=log_df)
plt.title('Churn and Online Security')
plt.show()


# In[59]:


sns.countplot(x='Churn', hue='OnlineBackup', data=log_df)
plt.title('Churn and OnlineBackup')
plt.show()


# In[60]:


sns.countplot(x='Churn', hue='DeviceProtection', data=log_df)
plt.title('Churn and DeviceProtection')
plt.show()


# In[61]:


sns.countplot(x='Churn', hue='TechSupport', data=log_df)
plt.title('Churn and TechSupport')
plt.show()


# In[62]:


sns.countplot(x='Churn', hue='StreamingTV', data=log_df)
plt.title('Churn and StreamingTV')
plt.show()


# In[63]:


sns.countplot(x='Churn', hue='StreamingMovies', data=log_df)
plt.title('Churn and StreamingMovies')
plt.show()


# In[64]:


sns.countplot(x='Churn', hue='PaperlessBilling', data=log_df)
plt.title('Churn and PaperlessBilling')
plt.show()


# In[66]:


#initial model logit function
initial_mdl_all = logit("Churn ~ Gender + Techie + Port_modem + Tablet + Phone + Multiple + OnlineSecurity+ OnlineBackup + DeviceProtection + TechSupport + StreamingTV + StreamingMovies + PaperlessBilling", data = log_df).fit()

print(initial_mdl_all.params)


# In[68]:


print(initial_mdl_all.summary())


# In[69]:


#reduced model logit function
initial_mdl_reduced_f = logit("Churn ~ Gender + Techie + Phone + Multiple + OnlineBackup + DeviceProtection + TechSupport + StreamingTV + StreamingMovies", data = log_df).fit()

print(initial_mdl_reduced_f.params)
print(initial_mdl_reduced_f.summary())


# In[71]:


# Predict probabilities of class 1 (churn) using the trained logistic regression model
y_pred_prob = initial_mdl_reduced_f.predict()

# Convert predicted probabilities to binary predictions
# 0.5 threshold 1 for churn yes
y_pred = (y_pred_prob > 0.5).astype(int)

# 'y_actual' contains the true labels
# confusion matrix
conf_matrix = confusion_matrix(log_df['Churn'], y_pred)

# Print confusion matrix
print("Confusion Matrix:")
print(conf_matrix)


# In[72]:


# Assign values from the confusion matrix
#forumla from datacamp
TP = 841
TN = 6605
FP = 573
FN = 1750

# Calculate accuracy
accuracy = (TP + TN) / (TP + TN + FP + FN)

print("Accuracy:", accuracy)


# In[77]:


# Define the regression equation using the coefficients obtained from the model
intercept = -3.2039
coefficients = [0.1289, 0.4640, -0.1954, 0.7076, 0.2791, 0.2696, 0.1450, 1.2341, 1.5256]

# the predictor variables. use example value
gender = 1  
techie = 0  
phone = 1  
multiple = 1
online_backup = 1  
device_protection = 0
tech_support = 1 
streaming_tv = 0  
streaming_movies = 1  

# Calculate the log-odds. 
logit_p = intercept + sum(coeff * val for coeff, val in zip(coefficients, [gender, techie, phone, multiple, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]))

# Calculate the probability using the logistic function
p = 1 / (1 + math.exp(-logit_p))

print("Probability of Churn:", p)


# In[ ]:




