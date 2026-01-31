#!/usr/bin/env python
# coding: utf-8

# In[30]:


#import libraries
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

data= load_iris()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size = 0.2, random_state = 42)

depths = range(1, 11)
train_acc = []
test_acc = []


# In[28]:


#data preparation 
from sklearn.tree import DecisionTreeClassifier
clf = DecisionTreeClassifier(max_depth = 3)
clf.fit(X_train, y_train)


# In[29]:


#model evaluation
from sklearn.metrics import accuracy_score
y_pred = clf.predict(X_test)
print(f"Accuracy:{accuracy_score(y_test, y_pred):.2f}")


# In[32]:


from sklearn.model_selection import GridSearchCV

param_grid = {'max_depth': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}

# 3. Initialize the Grid Search with Cross-Validation
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# 4. Output the results
print(f"Best Max Depth: {grid_search.best_params_['max_depth']}")
print(f"Best Cross-Validation Accuracy: {grid_search.best_score_:.2f}")

# 5. Evaluate on the final test set
best_model = grid_search.best_estimator_
print(f"Final Test Accuracy: {best_model.score(X_test, y_test):.2f}")


# In[33]:


# Loop through different depths
for depth in depths:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    clf.fit(X_train, y_train)
    
    # Calculate Accuracy
    train_acc.append(accuracy_score(y_train, clf.predict(X_train)))
    test_acc.append(accuracy_score(y_test, clf.predict(X_test)))

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(depths, train_acc, label='Training Accuracy', marker='o')
plt.plot(depths, test_acc, label='Testing Accuracy', marker='o')
plt.xlabel('Max Depth of Tree')
plt.ylabel('Accuracy')
plt.title('Finding the Optimal Tree Depth')
plt.legend()

plt.grid(True)
plt.show()


# In[ ]:




