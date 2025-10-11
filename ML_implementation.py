import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, f1_score, recall_score

#-----------------------------------------------
#Load Data
#-----------------------------------------------
def outlier_remove(method, data):
    if method.lower() == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1

        df_iqr = data[~((data > (Q3 + 1.5 * IQR)) | (data < (Q1 - 1.5 * IQR))).any(axis=1)]
        outliers = len(data) - len(df_iqr)

        return df_iqr, outliers

def fix_imbalance(method,data, target_column):
    if method.lower() == 'resampling':
        majority_class = data[data[target_column] == 0]
        minority_class = data[data[target_column] == 1]

        # Downsample majority class to match minority class size
        majority_downsampled = resample(
            majority_class,
            replace=False,  # sample without replacement
            n_samples=len(minority_class),  # match minority class
            random_state=42  # reproducibility
        )

        # Combine minority class with downsampled majority class
        df_balanced = pd.concat([minority_class, majority_downsampled])

        # Shuffle rows
        df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

        # Check class distribution
        return df_balanced

def strat_k_fold(X, y, model, n_splits=10, shuffle= True, random_state=42):
    skf = StratifiedKFold(n_splits, shuffle, random_state)

    # Accuracy
    acc_scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
    # Recall
    rec_scores = cross_val_score(model, X, y, cv=skf, scoring="recall")
    # Precision
    prec_scores = cross_val_score(model, X, y, cv=skf, scoring="precision")
    # F1 Score
    f1_scores = cross_val_score(model, X, y, cv=skf, scoring="f1")

    return acc_scores, rec_scores, prec_scores, f1_scores

def hyper_tuning(X,y,input_model,model):
    if input_model.lower() == 'logistic regression':
        param_dist = {
            "penalty": ["l1", "l2", "elasticnet"],  # Regularisation
            "C": [1, 0.1, 0.01],  #
            "solver": ["lbfgs", "liblinear", "newton-cg", "sag", "saga"],
            # Minimum number of samples required to split a node
            "max_iter": [100, 1000, 2500, 5000],  # Minimum number of samples required at a leaf node
        }
    elif input_model == 'decision tree':
        param_dist = {
            "max_depth": [None, 5, 10, 20, 30],
            # Maximum depth of the tree (None = nodes expanded until all leaves are pure)
            "min_samples_split": [2, 5, 10],  # Minimum number of samples required to split a node
            "min_samples_leaf": [1, 2, 4],  # Minimum number of samples required at a leaf node
            "max_features": ["sqrt", "log2", None],  # Number of features to consider when looking for best split
        }
    elif input_model == 'random forest':
        param_dist = {
            "n_estimators": [100, 200, 300, 400, 500],  # Number of trees in the forest
            "max_depth": [None, 5, 10, 20, 30],
            # Maximum depth of the tree (None = nodes expanded until all leaves are pure)
            "min_samples_split": [2, 5, 10],  # Minimum number of samples required to split a node
            "min_samples_leaf": [1, 2, 4],  # Minimum number of samples required at a leaf node
            "max_features": ["sqrt", "log2", None],  # Number of features to consider when looking for best split
            "bootstrap": [True]  # Whether bootstrap samples are used when building trees
        }
    else:
        raise ValueError(f"Unsupported model type: {input_model}")

    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=20,
        cv=5,
        scoring="accuracy",
        verbose=2,
        random_state=42
    )
    random_search.fit(X, y)
    best_model = random_search.best_estimator_
    best_params = random_search.best_params_

    return best_model,best_params

def ml_model(X_train,y_train, X_test, y_test,  input_model, tuning = False):
    ml_chain = {
        'logistic regression': LogisticRegression(),
        'random forest': RandomForestClassifier(),
        'decision tree': DecisionTreeClassifier(),
    }
    input_model = input_model.lower()
    model = ml_chain[input_model]
    if input_model == 'logistic regression':
        scaler = MinMaxScaler()
        scaler.fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)

    if tuning:
        best_model, best_params = hyper_tuning(X_train,y_train,input_model,model)
        y_pred_best = best_model.predict(X_test)

        acc_score = accuracy_score(y_test, y_pred_best)
        confusion_mat = confusion_matrix(y_test, y_pred_best)
        rec_score = recall_score(y_test, y_pred_best)
        prec_score = precision_score(y_test, y_pred_best)
        f_score = f1_score(y_test, y_pred_best)

        return acc_score, rec_score, prec_score, f_score, confusion_mat, best_model, best_params
    else:
        model.fit(X_train, y_train)
        acc_scores,rec_scores, prec_scores, f1_scores = strat_k_fold(X_train, y_train,model)

        return acc_scores,rec_scores, prec_scores, f1_scores

if __name__=='__main__':
    path = r"D:\BI_prj\ML_biomarker"
    os.chdir(path.replace("\\","/"))
    brst_canc = pd.read_csv("wisconsin_breast_cancer.csv")

    print(brst_canc.head(5))
    print(brst_canc.shape)
    print(brst_canc.info())
    print(brst_canc.describe())
    print(brst_canc.columns)
    print(brst_canc.isnull().sum())

    brst_canc.drop('id',axis=1,inplace=True)
    brst_canc.dropna(axis="columns",inplace=True)
    print(brst_canc.columns)
    print(brst_canc.shape)
    print(brst_canc['diagnosis'].unique())

    brst_canc['diagnosis'] = brst_canc['diagnosis'].map({'M': 1, 'B': 0})
    brst_canc_num = brst_canc.select_dtypes(include='number')

    # Correlation heatmap
    plt.figure(figsize=(10, 10))
    sns.heatmap(brst_canc_num.corr(), annot=False, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Feature Correlations")
    plt.savefig("Feature correlations.png")

    #Check class imbalance
    plt.figure(figsize=(5, 5))
    sns.countplot(x='diagnosis', data=brst_canc, edgecolor='black', hue='diagnosis')
    plt.xlabel("Diagnosis")
    plt.ylabel("Frequency")
    plt.savefig("Diagnosis freq.png")
    print("\nDataset distribution:",brst_canc['diagnosis'].value_counts())

    #Extract features
    features = [col for col in brst_canc.columns if col != 'diagnosis' and col.endswith('_mean')]

    for num, col in enumerate(features,start=1):
        plt.figure(figsize=(14, 6))

        #Histogra and KDE
        plt.subplot(1, 2, 1)
        sns.histplot(data=brst_canc,x=col,hue='diagnosis',kde =True, bins=30, element='step', stat='density')
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.title(f"Histogram & KDE of {col} by Diagnosis")

        plt.subplot(1, 2, 2)
        sns.boxplot(x="diagnosis",y=col,data=brst_canc,hue='diagnosis')
        plt.xlabel('diagnosis')
        plt.ylabel(col)
        plt.title(f"Boxplot of {col} by Diagnosis")

        plt.tight_layout()
        plt.savefig(f"{col}.png")

    #Creating empty list to store evaluation metrics
    log_reg_acc = []
    log_reg_recall = []
    log_reg_precision = []
    log_reg_f1 = []

    decision_tree_acc = []
    decision_tree_recall = []
    decision_tree_precision = []
    decision_tree_f1 = []

    random_forest_acc = []
    random_forest_recall = []
    random_forest_precision = []
    random_forest_f1 = []

    # SCALING ONLY

    # Separate Features from Target
    X = brst_canc[features]
    y = brst_canc["diagnosis"]

    #Data splitting into training(80%) and testing(20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    train_data = X_train.copy()
    train_data['diagnosis'] = y_train.values #(y_train is series)

    print("Train size:", X_train.shape, y_train.shape)
    print("Test size:", X_test.shape, y_test.shape)

    print("\ny_train distribution",y_train.value_counts())
    print("\ny_test distribution",y_test.value_counts())


    run_model = ['logistic regression', 'random forest','decision tree']

    #Scaling Only
    for run_ml in run_model:
        acc_scores, rec_scores, prec_scores, f1_scores = ml_model(X_train,y_train,X_test, y_test, run_ml,tuning=False)
        print(f"\n {run_ml} model Metrics SCALING ONLY:")
        if run_ml == 'logistic regression':
            log_reg_acc.append(float(acc_scores.mean()))
            log_reg_recall.append(float(rec_scores.mean()))
            log_reg_precision.append(float(prec_scores.mean()))
            log_reg_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

        elif run_ml == 'decision tree':
            decision_tree_acc.append(float(acc_scores.mean()))
            decision_tree_recall.append(float(rec_scores.mean()))
            decision_tree_precision.append(float(prec_scores.mean()))
            decision_tree_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

        elif run_ml == 'random forest':
            random_forest_acc.append(float(acc_scores.mean()))
            random_forest_recall.append(float(rec_scores.mean()))
            random_forest_precision.append(float(prec_scores.mean()))
            random_forest_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

    #OUTLIER REMOVAL ONLY
    df_iqr, outlier =outlier_remove('iqr',train_data)

    # Separate Features from Target
    X_train = df_iqr[features]
    y_train = df_iqr["diagnosis"]

    for run_ml in run_model:
        acc_scores, rec_scores, prec_scores, f1_scores = ml_model(X_train,y_train,X_test, y_test, run_ml,tuning=False)
        print(f"\n {run_ml} model Metrics OUTLIER REMOVAL ONLY:")
        if run_ml == 'logistic regression':
            log_reg_acc.append(float(acc_scores.mean()))
            log_reg_recall.append(float(rec_scores.mean()))
            log_reg_precision.append(float(prec_scores.mean()))
            log_reg_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

        elif run_ml == 'decision tree':
            decision_tree_acc.append(float(acc_scores.mean()))
            decision_tree_recall.append(float(rec_scores.mean()))
            decision_tree_precision.append(float(prec_scores.mean()))
            decision_tree_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

        elif run_ml == 'random forest':
            random_forest_acc.append(float(acc_scores.mean()))
            random_forest_recall.append(float(rec_scores.mean()))
            random_forest_precision.append(float(prec_scores.mean()))
            random_forest_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

    # FIX THE CLASS IMBALANCE
    df_balanced = fix_imbalance('resampling',train_data,'diagnosis')
    X_train = df_balanced[features]
    y_train = df_balanced["diagnosis"] #in order to match the shape

    for run_ml in run_model:
        acc_scores, rec_scores, prec_scores, f1_scores = ml_model(X_train,y_train,X_test, y_test, run_ml,tuning=False)
        print(f"\n {run_ml} model Metrics OUTLIER REMOVAL ONLY:")
        if run_ml == 'logistic regression':
            log_reg_acc.append(float(acc_scores.mean()))
            log_reg_recall.append(float(rec_scores.mean()))
            log_reg_precision.append(float(prec_scores.mean()))
            log_reg_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

        elif run_ml == 'decision tree':
            decision_tree_acc.append(float(acc_scores.mean()))
            decision_tree_recall.append(float(rec_scores.mean()))
            decision_tree_precision.append(float(prec_scores.mean()))
            decision_tree_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

        elif run_ml == 'random forest':
            random_forest_acc.append(float(acc_scores.mean()))
            random_forest_recall.append(float(rec_scores.mean()))
            random_forest_precision.append(float(prec_scores.mean()))
            random_forest_f1.append(float(f1_scores.mean()))
            print("\n10-Fold Stratified Cross Validation Results:")
            print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
            print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
            print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

    tr_score_data = []
    experiments = ['Scaled Data', 'Outlier Removal', 'Resampling']

    for i, exp in enumerate(experiments):
        tr_score_data.append({
            'Experiment': exp,
            'Model': 'Logistic Regression',
            'Accuracy': log_reg_acc[i],
            'Recall': log_reg_recall[i],
            'Precision': log_reg_precision[i],
            'F1': log_reg_f1[i]
        })
        tr_score_data.append({
            'Experiment': exp,
            'Model': 'Decision Tree',
            'Accuracy': decision_tree_acc[i],
            'Recall': decision_tree_recall[i],
            'Precision': decision_tree_precision[i],
            'F1': decision_tree_f1[i]
        })
        tr_score_data.append({
            'Experiment': exp,
            'Model': 'Random Forest',
            'Accuracy': random_forest_acc[i],
            'Recall': random_forest_recall[i],
            'Precision': random_forest_precision[i],
            'F1': random_forest_f1[i]
        })

    tr_score_table = pd.DataFrame(tr_score_data)
    print(tr_score_table)
    tr_score_table.to_csv("TrainDataPre_model_scores.csv", index=False)
    #======================================================================================================================
    #HYPERPARAMETER TUNING
    """
    Based on the evaluation metrics of different data transformation methods, resampling on training data performs better when compared across models.
    Therefore for hyperparameter tuning I will choose training data + resampling
    NOTE : Outlier removal seems to worsen the evaluation scores, therefore I decided to skip resampling and outlier removal mixing.
    
    *As we continue down, the training data have undergone resampling while testing data remains untouched.
    """

    X_train = df_balanced[features]
    y_train = df_balanced["diagnosis"]

# # Print the best parameters found
# print("\nBest LR Hyperparameters from RandomizedSearchCV:")
# print(best_params)
#
# # Get the Best model
# best_lr_model = random_search.best_estimator_
#
# # Use the best model to predict on the test set
# y_pred_best = best_lr_model.predict(X_test_scaled)
#
# print("\nLogistic Regression Model Performance with Best Hyperparameters:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred_best):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred_best)}")
# print(f"Recall               : {recall_score(y_test, y_pred_best)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred_best):.4f}")
# print(f"F1 Score             : {f1_score(y_test, y_pred_best):.4f}")
#
# #DECISION TRESS
# #===============================
# param_dist = {
#     "max_depth": [None, 5, 10, 20, 30],         # Maximum depth of the tree (None = nodes expanded until all leaves are pure)
#     "min_samples_split": [2, 5, 10],            # Minimum number of samples required to split a node
#     "min_samples_leaf": [1, 2, 4],              # Minimum number of samples required at a leaf node
#     "max_features": ["sqrt", "log2", None],     # Number of features to consider when looking for best split
# }
#
# dt_model = DecisionTreeClassifier()
#
# # RandomizedSearchCV setup
# # - cv=5 means 5-fold cross-validation
# # - n_iter=20 means test 20 random combinations from param_dist
# # - scoring='accuracy' means we'll optimize for accuracy
# random_search = RandomizedSearchCV(
#     estimator=dt_model,
#     param_distributions=param_dist,
#     n_iter=20,
#     cv=5,
#     scoring="accuracy",
#     verbose=2,
#     random_state=42
# )
#
#
# random_search.fit(X_train_scaled, y_train)
#
# # Print the best parameters found
# print("\nBest DT Hyperparameters from RandomizedSearchCV:")
# print(random_search.best_params_)
#
# # Get the Best model
# best_dt_model = random_search.best_estimator_
#
# # Use the best model to predict on the test set
# y_pred_best = best_dt_model.predict(X_test_scaled)
#
# print("\nDecision Tree Model Performance with Best Hyperparameters:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred_best):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred_best)}")
# print(f"Recall               : {recall_score(y_test, y_pred_best)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred_best):.4f}")
# print(f"F1 Score             : {f1_score(y_test, y_pred_best):.4f}")
#
# #RANDOMN FORESTS
# #===============================
#
# param_dist = {
#     "n_estimators": [100, 200, 300, 400, 500],  # Number of trees in the forest
#     "max_depth": [None, 5, 10, 20, 30],         # Maximum depth of the tree (None = nodes expanded until all leaves are pure)
#     "min_samples_split": [2, 5, 10],            # Minimum number of samples required to split a node
#     "min_samples_leaf": [1, 2, 4],              # Minimum number of samples required at a leaf node
#     "max_features": ["sqrt", "log2", None],     # Number of features to consider when looking for best split
#     "bootstrap": [True]                  # Whether bootstrap samples are used when building trees
# }
#
# # Initialize the Random Forest Classifier
# rf_model = RandomForestClassifier(random_state=42, oob_score=True)
#
# # RandomizedSearchCV setup
# # - cv=5 means 5-fold cross-validation
# # - n_iter=20 means test 20 random combinations from param_dist
# # - scoring='accuracy' means we'll optimize for accuracy
# random_search = RandomizedSearchCV(
#     estimator=rf_model,
#     param_distributions=param_dist,
#     n_iter=20,
#     cv=5,
#     scoring="accuracy",
#     verbose=2,
#     random_state=42
# )
#
# # Fit RandomizedSearchCV on the training data
# random_search.fit(X_train_scaled, y_train)
#
# # Print the best parameters found
# print("\nBest Hyperparameters from RandomizedSearchCV:")
# print(random_search.best_params_)
#
# # Get the Best model
# best_rf_model = random_search.best_estimator_
#
# # OOB score of the best model
# print(f"\nOOB Score (Best Model): {best_rf_model.oob_score_:.4f}")
#
# # Use the best model to predict on the test set
# y_pred_best = best_rf_model.predict(X_test_scaled)
#
# # Evaluate performance on test set
# print("\nRandom Forest Model Performance with Best Hyperparameters:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred_best):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred_best)}")
# print(f"Recall               : {recall_score(y_test, y_pred_best)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred_best):.4f}")
# print(f"F1 Score             : {f1_score(y_test, y_pred_best):.4f}")
#
# """
# Among the model after hyperparameter tuning,
# Random Forest model showed the highest:
# Accuracy - 0.9737
# Recall - 0.9767
# Since breast cancer data, recall needs to be given importance as False negatives can be high risk, while false positive pose only low risk
# """