"""
Step 3 - Class balancing with ADASYN
------------------------------------
Code for: M. Dholey et al., "Ensemble Methods with [18F]FDG-PET/CT Radiomics in Breast Cancer
Response Prediction", PReMI 2023, LNCS 14301, Springer, pp. 369-379.
https://doi.org/10.1007/978-3-031-45170-6_38

Loads the radiomic feature CSV (class label in the 'class' column, numeric features only),
caches it as X.pkl / Y.pkl and oversamples the minority class with ADASYN to create a
class-balanced synthetic feature dataset.
"""
import pandas as pd
import matplotlib.pyplot as plt # to plot graph
import seaborn as sns # for intractve graphs
import numpy as np
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import ADASYN
from imblearn.over_sampling import SVMSMOTE
from imblearn.ensemble import  RUSBoostClassifier
from imblearn.combine import SMOTETomek
from imblearn.combine import SMOTEENN

# Read the feature CSV, fill missing values with 0 and cache features (X.pkl) and labels (Y.pkl)
def convertCsvToDataFrame(csvpath):
    feat_data = pd.read_csv(csvpath)
    print(feat_data.head())
    # target_labels = iris_data[['class']]
    target_labels = feat_data.iloc[:, -1]
    data = feat_data.drop(['class'], axis=1)
    feature_names = data.columns
    print(feature_names.tolist())
    print(target_labels.tolist())
    # transfer numeric columns as float
    data[feature_names] = data[feature_names].fillna(0)
    for col in feature_names:
        data[col] = data[col].astype('float')
    target_labels.to_pickle("./Y.pkl")
    data.to_pickle("./X.pkl")

def loadDataFrames():
    print('Reading Pickle Files...')
    X = pd.read_pickle("./X.pkl")
    Y = pd.read_pickle("./Y.pkl")
    print('Database Reading Done...')
    print('***********************************X')
    print(X.head())
    print('***********************************Y')
    print(Y.head())
    return X, Y

def showClassCountBarChart(y):
    from collections import Counter
    from numpy import where
    #labels = np.asarray(Y)
    ax = sns.countplot(x='class', data=y)
    plt.show(block=True)

# Encode labels, show class counts before and after ADASYN, and build the balanced dataset
def dataPreProcessing(X,Y):
    labels = np.asarray(Y)
    le = LabelEncoder()
    le.fit(labels)
    labels = le.transform(labels)
    y = pd.DataFrame({'class': np.array(labels)})
    showClassCountBarChart(y)
    smt = ADASYN(random_state=42)
    # NOTE: fit_sample was renamed fit_resample in imbalanced-learn 0.8
    X_smt, y_smt = smt.fit_sample(X, y)
    showClassCountBarChart(y_smt)
    y_smt = le.inverse_transform(np.asarray(y_smt))
    y_smt = pd.DataFrame({'class': y_smt})
    XY = pd.concat([X_smt, y_smt], axis=1, sort=False)
    print(XY.head())
    # Save the balanced dataset (used as input of Step 4)
    #XY.to_csv("./output/balanced.csv", index=False, sep=',', encoding='utf-8',  header='true')


# Feature CSV from Step 2 (non-numeric columns such as file names must be removed first)
csvpath = './output/result.csv'
convertCsvToDataFrame(csvpath)

X,Y = loadDataFrames()
print(Y.unique())
dataPreProcessing(X,Y)
