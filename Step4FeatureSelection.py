"""
Step 4 - Hybrid ensemble feature selection (Algorithm 1)
--------------------------------------------------------
Code for: M. Dholey et al., "Ensemble Methods with [18F]FDG-PET/CT Radiomics in Breast Cancer
Response Prediction", PReMI 2023, LNCS 14301, Springer, pp. 369-379.
https://doi.org/10.1007/978-3-031-45170-6_38

For every subset size k = 1..100:
  1. Features are selected independently by filter methods (Pearson correlation, chi-squared),
     a wrapper method (recursive feature elimination with logistic regression) and embedded
     methods (logistic regression, random forest, LightGBM).
  2. Features are ranked by how many methods selected them; the top k form the subset S'.
  3. S' is evaluated with 10-fold cross-validation (Gaussian NB, random forest, MLP) and the
     mean accuracy is recorded.
Outputs: ./featdataset/sig_<k>.csv (selected-feature dataset), ./featdataset/rank_<k>.csv
(feature ranking) and itracc.csv (k, mean accuracy). The smallest k with the highest
accuracy gives the final feature subset (8 features for PET and 76 for CT in the paper).
Create the ./featdataset folder before running.
"""
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt # to plot graph
from sklearn.metrics import mean_squared_error
import numpy as np
from sklearn.preprocessing import LabelEncoder
from feature_selector import FeatureSelector
from sklearn.model_selection import train_test_split
from sklearn import model_selection
from sklearn.svm import SVC
import random
import csv
from sklearn.ensemble import RandomForestClassifier


def convertCsvToDataFrame(csvpath):
    feat_data = pd.read_csv(csvpath)
    #print(feat_data.head())
    # target_labels = iris_data[['class']]
    target_labels = feat_data.iloc[:, -1]
    data = feat_data.drop(['class'], axis=1)
    feature_names = data.columns
    #print(feature_names.tolist())
    #print(target_labels.tolist())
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

# Remove features that have a single unique value
def dataCleaning(X,Y):
    print(X.shape)
    fs = FeatureSelector(data=X, labels=Y)
    fs.identify_single_unique()
    fs.plot_unique()
    single_unique = fs.ops['single_unique']
    X = X.drop(single_unique, axis=1)
    print(X.shape)
    return X,Y

# Filter method: top-k features by absolute Pearson correlation with the label
def cor_selector(X, y,num_feats):
    cor_list = []
    feature_name = X.columns.tolist()
    # calculate the correlation with y for each feature
    for i in X.columns.tolist():
        cor = np.corrcoef(X[i], y)[0, 1]
        cor_list.append(cor)
    # replace NaN with 0
    cor_list = [0 if np.isnan(i) else i for i in cor_list]
    # feature name
    cor_feature = X.iloc[:,np.argsort(np.abs(cor_list))[-num_feats:]].columns.tolist()
    # feature selection? 0 for not select, 1 for select
    cor_support = [True if i in cor_feature else False for i in feature_name]
    return cor_support, cor_feature

def saveSigFeatureDataCSV(feat, label, iteration):
    dataset  = pd.concat([feat, label], axis=1, sort=False)
    path = './featdataset/sig_'+str(iteration)+".csv"
    dataset.to_csv(path, index = False, header=True)

def saveSigFeatureRankCSV(feat, iteration):
    path = './featdataset/rank_'+str(iteration)+".csv"
    feat.to_csv(path, index = False, header=True)

# Hybrid feature selection loop (Algorithm 1)
def featureSelection(X,Y):
    feature_name = X.columns.tolist()
    labels = np.asarray(Y)
    le = LabelEncoder()
    le.fit(labels)
    y = le.transform(labels)
    cls_accuracy = []
    y_str = le.inverse_transform(y)
    y_df = pd.DataFrame(y_str, columns=['target'])

    for k in range(1,101):
        num_feats = k
        cor_support, cor_feature = cor_selector(X, y, num_feats)
        print(str(len(cor_feature)), 'selected features')

        from sklearn.feature_selection  import SelectKBest
        from sklearn.feature_selection import chi2
        from sklearn.preprocessing import MinMaxScaler
        # Filter method: chi-squared on min-max normalised features
        X_norm = MinMaxScaler().fit_transform(X)
        chi_selector = SelectKBest(chi2, k=num_feats)
        chi_selector.fit(X_norm, y)
        chi_support = chi_selector.get_support()
        chi_feature = X.loc[:, chi_support].columns.tolist()
        print(str(len(chi_feature)), 'selected features')

        from sklearn.feature_selection import RFE
        from sklearn.linear_model import LogisticRegression

        # Wrapper method: recursive feature elimination
        rfe_selector = RFE(estimator=LogisticRegression(), n_features_to_select=num_feats, step=10, verbose=5)
        rfe_selector.fit(X_norm, y)
        rfe_support = rfe_selector.get_support()
        rfe_feature = X.loc[:, rfe_support].columns.tolist()
        print(str(len(rfe_feature)), 'selected features')

        from sklearn.feature_selection import SelectFromModel
        from sklearn.linear_model import LogisticRegression

        # Embedded methods: logistic regression, random forest and LightGBM importances
        embeded_lr_selector = SelectFromModel(LogisticRegression(penalty="l2"), max_features=num_feats)
        embeded_lr_selector.fit(X_norm, y)

        embeded_lr_support = embeded_lr_selector.get_support()
        embeded_lr_feature = X.loc[:, embeded_lr_support].columns.tolist()
        print(str(len(embeded_lr_feature)), 'selected features')

        from sklearn.feature_selection import SelectFromModel
        from sklearn.ensemble import RandomForestClassifier

        embeded_rf_selector = SelectFromModel(RandomForestClassifier(n_estimators=100), max_features=num_feats)
        embeded_rf_selector.fit(X, y)

        embeded_rf_support = embeded_rf_selector.get_support()
        embeded_rf_feature = X.loc[:, embeded_rf_support].columns.tolist()
        print(str(len(embeded_rf_feature)), 'selected features')

        from sklearn.feature_selection import SelectFromModel
        from lightgbm import LGBMClassifier

        lgbc = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=32, colsample_bytree=0.2,
                              reg_alpha=3, reg_lambda=1, min_split_gain=0.01, min_child_weight=40)

        embeded_lgb_selector = SelectFromModel(lgbc, max_features=num_feats)
        embeded_lgb_selector.fit(X, y)

        embeded_lgb_support = embeded_lgb_selector.get_support()
        embeded_lgb_feature = X.loc[:, embeded_lgb_support].columns.tolist()
        print(str(len(embeded_lgb_feature)), 'selected features')

        # Rank features by the number of methods that selected them and keep the top k (subset S')
        # put all selection together
        feature_selection_df = pd.DataFrame(
            {'Feature': feature_name, 'Pearson': cor_support, 'Chi-2': chi_support, 'RFE': rfe_support,
             'Logistics': embeded_lr_support,
             'Random Forest': embeded_rf_support, 'LightGBM': embeded_lgb_support})
        # count the selected times for each feature
        feature_selection_df['Total'] = np.sum(feature_selection_df, axis=1)
        # display the top 100
        feature_selection_df = feature_selection_df.sort_values(['Total', 'Feature'], ascending=False)
        feature_selection_df.index = range(1, len(feature_selection_df) + 1)
        print(feature_selection_df.head(num_feats))
        feat_list = feature_selection_df['Feature'].tolist()
        top_feat = []
        for i in range(0,num_feats):
            top_feat.append(feat_list[i])
        #print(top_feat)

        train = X[top_feat]
        saveSigFeatureDataCSV(train, y_df, k)

        # Evaluate S' with 10-fold CV; record the mean accuracy of three classifiers for this k
        kfold = model_selection.KFold(n_splits=10)
        #model_clf = MLPClassifier(hidden_layer_sizes=(8,8,8), activation='relu', solver='adam', max_iter=500)
        model_clf = GaussianNB()
        results_kfold = model_selection.cross_val_score(model_clf, train, y, cv=kfold)
        acc = results_kfold.mean()*100.0
        model_clf = RandomForestClassifier(random_state=0)
        results_kfold = model_selection.cross_val_score(model_clf, train, y, cv=kfold)
        acc = acc + results_kfold.mean() * 100.0
        model_clf = MLPClassifier(alpha=1, max_iter=10000)
        results_kfold = model_selection.cross_val_score(model_clf, train, y, cv=kfold)
        acc = acc + results_kfold.mean() * 100.0
        acc = acc/3.0
        cls_accuracy.append([k,acc])
        print('*****************************************************\n')
        print(cls_accuracy)
        saveSigFeatureRankCSV(feature_selection_df,k)
        #feature_selection_df.to_csv('./sigfeatinfo.csv', index = False, header=True)


    with open('itracc.csv', 'w', newline='') as f:
        fwriter = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
        fwriter.writerows(cls_accuracy)



random.seed(42)
# Balanced (ADASYN) feature CSV from Step 3, class label in the 'class' column
#csvpath = './output/pet_balanced.csv'
csvpath = './output/ct_adasyn_3000.csv'
convertCsvToDataFrame(csvpath)
X,Y = loadDataFrames()
#print(Y.unique())
X,Y = dataCleaning(X,Y)
featureSelection(X,Y)
plt.show(block=True)