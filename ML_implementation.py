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
features = brst_canc.drop('diagnosis', axis=1).columns.tolist()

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

print("Train size:", X_train.shape, y_train.shape)
print("Test size:", X_test.shape, y_test.shape)

print("\ny_train distribution",y_train.value_counts())
print("\ny_test distribution",y_test.value_counts())


#LOGISTIC REGRESSION
#===============================

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(solver='liblinear', random_state=42, penalty='l2')
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nLogistic Regression model Metrics SCALING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

log_reg_acc.append(float(acc_scores.mean()))
log_reg_recall.append(float(rec_scores.mean()))
log_reg_precision.append(float(prec_scores.mean()))
log_reg_f1.append(float(f1_scores.mean()))

# print("\nLogistic Regression model Metrics without preprocessing:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#DECISION TRESS
#===============================

model = DecisionTreeClassifier()
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nDecision Tree model Metrics SCALING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

decision_tree_acc.append(float(acc_scores.mean()))
decision_tree_recall.append(float(rec_scores.mean()))
decision_tree_precision.append(float(prec_scores.mean()))
decision_tree_f1.append(float(f1_scores.mean()))

# print("\nDecision Tree model Metrics without preprocessing:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#RANDOMN FORESTS
#===============================

model = RandomForestClassifier(random_state=42, oob_score=True)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nRandom Forest model Metrics SCALING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
print(f"OOB Score            : {model.oob_score_:.4f}")

random_forest_acc.append(float(acc_scores.mean()))
random_forest_recall.append(float(rec_scores.mean()))
random_forest_precision.append(float(prec_scores.mean()))
random_forest_f1.append(float(f1_scores.mean()))

# print("\nRandom Forest model Metrics after Changes:")
# print(f"OOB Score            : {model.oob_score_:.4f}")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")
#--------------------------------------------------------------------------------------------------------------------
#OUTLIER REMOVAL ONLY
Q1 = brst_canc.quantile(0.25)
Q3 = brst_canc.quantile(0.75)
IQR = Q3 - Q1

df_iqr = brst_canc[~((brst_canc > (Q3+1.5*IQR)) | (brst_canc < (Q1-1.5*IQR))).any(axis=1)]
print(f"Removed {len(brst_canc)-len(df_iqr)} outliers")

# Separate Features from Target
X = df_iqr[features]
y = df_iqr["diagnosis"]

#Data splitting into training(80%) and testing(20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Train size:", X_train.shape, y_train.shape)
print("Test size:", X_test.shape, y_test.shape)

print("\ny_train distribution",y_train.value_counts())
print("\ny_test distribution",y_test.value_counts())

#LOGISTIC REGRESSION
#===============================

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(solver='liblinear', random_state=42, penalty='l2')
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nLogistic Regression model Metrics OUTLIER REMOVAL ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

log_reg_acc.append(float(acc_scores.mean()))
log_reg_recall.append(float(rec_scores.mean()))
log_reg_precision.append(float(prec_scores.mean()))
log_reg_f1.append(float(f1_scores.mean()))

# print("\nLogistic Regression model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#DECISION TRESS
#===============================

model = DecisionTreeClassifier()
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nDecision Tree model Metrics OUTLIER REMOVAL ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

decision_tree_acc.append(float(acc_scores.mean()))
decision_tree_recall.append(float(rec_scores.mean()))
decision_tree_precision.append(float(prec_scores.mean()))
decision_tree_f1.append(float(f1_scores.mean()))

# print("\nDecision Tree model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#RANDOMN FORESTS
#===============================

model = RandomForestClassifier(random_state=42, oob_score=True)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nRandom Forest model Metrics OUTLIER REMOVAL ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
print(f"OOB Score            : {model.oob_score_:.4f}")

random_forest_acc.append(float(acc_scores.mean()))
random_forest_recall.append(float(rec_scores.mean()))
random_forest_precision.append(float(prec_scores.mean()))
random_forest_f1.append(float(f1_scores.mean()))

# print("\nRandom Forest model Metrics after Changes:")
# print(f"OOB Score            : {model.oob_score_:.4f}")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#-------------------------------------------------------------------------------------------------------------------
# FIX THE CLASS IMBALANCE

majority_class = brst_canc[brst_canc['diagnosis'] == 0]
minority_class = brst_canc[brst_canc['diagnosis'] == 1]

# Downsample majority class to match minority class size
majority_downsampled = resample(
    majority_class,
    replace=False,               # sample without replacement
    n_samples=len(minority_class),  # match minority class
    random_state=42              # reproducibility
)

# Combine minority class with downsampled majority class
df_balanced = pd.concat([minority_class, majority_downsampled])

# Shuffle rows
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Check class distribution
print(df_balanced['diagnosis'].value_counts())
X = df_balanced[features]
y = df_balanced["diagnosis"]

#Data splitting into training(80%) and testing(20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Train size:", X_train.shape, y_train.shape)
print("Test size:", X_test.shape, y_test.shape)

print("\ny_train distribution",y_train.value_counts())
print("\ny_test distribution",y_test.value_counts())

#LOGISTIC REGRESSION
#===============================

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(solver='liblinear', random_state=42, penalty='l2')
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nLogistic Regression model Metrics RESAMPLING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

log_reg_acc.append(float(acc_scores.mean()))
log_reg_recall.append(float(rec_scores.mean()))
log_reg_precision.append(float(prec_scores.mean()))
log_reg_f1.append(float(f1_scores.mean()))

# print("\nLogistic Regression model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#DECISION TRESS
#===============================

model = DecisionTreeClassifier()
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nDecision Tree model Metrics RESAMPLING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

decision_tree_acc.append(float(acc_scores.mean()))
decision_tree_recall.append(float(rec_scores.mean()))
decision_tree_precision.append(float(prec_scores.mean()))
decision_tree_f1.append(float(f1_scores.mean()))

# print("\nDecision Tree model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#RANDOMN FORESTS
#===============================

model = RandomForestClassifier(random_state=42, oob_score=True)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nRandom Forest model Metrics RESAMPLING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
print(f"OOB Score            : {model.oob_score_:.4f}")

random_forest_acc.append(float(acc_scores.mean()))
random_forest_recall.append(float(rec_scores.mean()))
random_forest_precision.append(float(prec_scores.mean()))
random_forest_f1.append(float(f1_scores.mean()))

# print("\nRandom Forest model Metrics after Changes:")
# print(f"OOB Score            : {model.oob_score_:.4f}")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")



# log_reg_score = {ml_models,operation,log_reg_acc,log_reg_precision,log_reg_f1}
#
# decision_tree_score = {ml_models,operation,decision_tree_acc,decision_tree_precision,decision_tree_f1}
#
# random_forest_score = {ml_models,operation,random_forest_acc,random_forest_precision,random_forest_f1}

print("\nLogistic regression accuracy:",log_reg_acc)
print("\nLogistic regression precision:",log_reg_precision)
print("\nLogistic regression F1-score:",log_reg_f1)
print("\nDecision trees accuracy:",decision_tree_acc)
print("\nDecision trees precision",decision_tree_precision)
print("\nDecision trees F1-score:",decision_tree_f1)
print("\nRandom forest accuracy:",random_forest_acc)
print("\nRandom forest precision",random_forest_precision)
print("\nRandom forest F1-score:",random_forest_f1)

score_data = []
experiments = ['Scaled Data', 'Outlier Removal', 'Resampling']

for i, exp in enumerate(experiments):
    score_data.append({
        'Experiment': exp,
        'Model': 'Logistic Regression',
        'Accuracy': log_reg_acc[i],
        'Recall': log_reg_recall[i],
        'Precision': log_reg_precision[i],
        'F1': log_reg_f1[i]
    })
    score_data.append({
        'Experiment': exp,
        'Model': 'Decision Tree',
        'Accuracy': decision_tree_acc[i],
        'Recall': decision_tree_recall[i],
        'Precision': decision_tree_precision[i],
        'F1': decision_tree_f1[i]
    })
    score_data.append({
        'Experiment': exp,
        'Model': 'Random Forest',
        'Accuracy': random_forest_acc[i],
        'Recall': random_forest_recall[i],
        'Precision': random_forest_precision[i],
        'F1': random_forest_f1[i]
    })

score_table = pd.DataFrame(score_data)
print(score_table)
score_table.to_csv("FullDataPre_model_scores.csv", index=False)


#==================================================================================================================
"""
APPLYING PROCESS ONLY TO TRAINING DATA
This is because to leave test data as it is so model can be well evaluated on an unseen data, which mimicks the real world data
"""

tr_log_reg_acc = []
tr_log_reg_recall = []
tr_log_reg_precision = []
tr_log_reg_f1 = []

tr_decision_tree_acc = []
tr_decision_tree_recall = []
tr_decision_tree_precision = []
tr_decision_tree_f1 = []

tr_random_forest_acc = []
tr_random_forest_recall = []
tr_random_forest_precision = []
tr_random_forest_f1 = []

# SCALING ONLY
# Separate Features from Target
X = brst_canc[features]
y = brst_canc["diagnosis"]

#Data splitting into training(80%) and testing(20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Train size:", X_train.shape, y_train.shape)
print("Test size:", X_test.shape, y_test.shape)

print("\ny_train distribution",y_train.value_counts())
print("\ny_test distribution",y_test.value_counts())


#LOGISTIC REGRESSION
#===============================

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)
model.fit(X_train_scaled, y_train)
y_pred2 = model.predict(X_test_scaled)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nLogistic Regression model Metrics SCALING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_log_reg_acc.append(float(acc_scores.mean()))
tr_log_reg_recall.append(float(rec_scores.mean()))
tr_log_reg_precision.append(float(prec_scores.mean()))
tr_log_reg_f1.append(float(f1_scores.mean()))

# print("\nLogistic Regression model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#DECISION TRESS
#===============================

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nDecision Tree model Metrics SCALING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_decision_tree_acc.append(float(acc_scores.mean()))
tr_decision_tree_recall.append(float(rec_scores.mean()))
tr_decision_tree_precision.append(float(prec_scores.mean()))
tr_decision_tree_f1.append(float(f1_scores.mean()))

# print("\nDecision Tree model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#RANDOMN FORESTS
#===============================

model = RandomForestClassifier(random_state=42, oob_score=True)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nRandom Forest model Metrics SCALING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_random_forest_acc.append(float(acc_scores.mean()))
tr_random_forest_recall.append(float(rec_scores.mean()))
tr_random_forest_precision.append(float(prec_scores.mean()))
tr_random_forest_f1.append(float(f1_scores.mean()))

# print("\nRandom Forest model Metrics after Changes:")
# print(f"OOB Score            : {model.oob_score_:.4f}")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")


#-------------------------------------------------------------------------------------------------------------------
#OUTLIER REMOVAL ONLY
train_data = X_train.copy()
train_data['diagnosis'] = y_train.values #(y_train is series)

Q1 = train_data.quantile(0.25)
Q3 = train_data.quantile(0.75)
IQR = Q3 - Q1

df_iqr = train_data[~((train_data > (Q3+1.5*IQR)) | (train_data < (Q1-1.5*IQR))).any(axis=1)]
print(f"Removed {len(train_data)-len(df_iqr)} outliers")

# Separate Features from Target
X_train = df_iqr[features]
y_train = df_iqr["diagnosis"]


#LOGISTIC REGRESSION
#===============================

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nLogistic Regression model Metrics OUTLIER REMOVAL ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_log_reg_acc.append(float(acc_scores.mean()))
tr_log_reg_recall.append(float(rec_scores.mean()))
tr_log_reg_precision.append(float(prec_scores.mean()))
tr_log_reg_f1.append(float(f1_scores.mean()))

# print("\nLogistic Regression model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#DECISION TRESS
#===============================

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nDecision Tree model Metrics OUTLIER REMOVAL ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_decision_tree_acc.append(float(acc_scores.mean()))
tr_decision_tree_recall.append(float(rec_scores.mean()))
tr_decision_tree_precision.append(float(prec_scores.mean()))
tr_decision_tree_f1.append(float(f1_scores.mean()))

# print("\nDecision Tree model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#RANDOMN FORESTS
#===============================

model = RandomForestClassifier(random_state=42, oob_score=True)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nRandom Forest model Metrics OUTLIER REMOVAL ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_random_forest_acc.append(float(acc_scores.mean()))
tr_random_forest_recall.append(float(rec_scores.mean()))
tr_random_forest_precision.append(float(prec_scores.mean()))
tr_random_forest_f1.append(float(f1_scores.mean()))

# print("\nRandom Forest model Metrics after Changes:")
# print(f"OOB Score            : {model.oob_score_:.4f}")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#---------------------------------------------------------------------------------------------------------------------
# FIX THE CLASS IMBALANCE
majority_class = train_data[train_data['diagnosis'] == 0]
minority_class = train_data[train_data['diagnosis'] == 1]

# Downsample majority class to match minority class size
majority_downsampled = resample(
    majority_class,
    replace=False,               # sample without replacement
    n_samples=len(minority_class),  # match minority class
    random_state=42              # reproducibility
)

# Combine minority class with downsampled majority class
df_balanced = pd.concat([minority_class, majority_downsampled])

# Shuffle rows
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Check class distribution
print(df_balanced['diagnosis'].value_counts())
X_train = df_balanced[features]
y_train = df_balanced["diagnosis"] #in order to match the shape

#LOGISTIC REGRESSION
#===============================

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nLogistic Regression model Metrics RESAMPLING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_log_reg_acc.append(float(acc_scores.mean()))
tr_log_reg_recall.append(float(rec_scores.mean()))
tr_log_reg_precision.append(float(prec_scores.mean()))
tr_log_reg_f1.append(float(f1_scores.mean()))

# print("\nLogistic Regression model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#DECISION TRESS
#===============================

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nDecision Tree model Metrics RESAMPLING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_decision_tree_acc.append(float(acc_scores.mean()))
tr_decision_tree_recall.append(float(rec_scores.mean()))
tr_decision_tree_precision.append(float(prec_scores.mean()))
tr_decision_tree_f1.append(float(f1_scores.mean()))

# print("\nDecision Tree model Metrics after Changes:")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")

#RANDOMN FORESTS
#===============================

model = RandomForestClassifier(random_state=42, oob_score=True)
model.fit(X_train_scaled, y_train)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Accuracy
acc_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
# Recall
rec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="recall")
# Precision
prec_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="precision")
# F1 Score
f1_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="f1")

print("\nRandom Forest model Metrics RESAMPLING ONLY:")
print("\n10-Fold Stratified Cross Validation Results:")
print(f"Accuracy       : {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")
print(f"Precision      : {prec_scores.mean():.4f} ± {prec_scores.std():.4f}")
print(f"F1 Score       : {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

tr_random_forest_acc.append(float(acc_scores.mean()))
tr_random_forest_recall.append(float(rec_scores.mean()))
tr_random_forest_precision.append(float(prec_scores.mean()))
tr_random_forest_f1.append(float(f1_scores.mean()))

# print("\nRandom Forest model Metrics after Changes:")
# print(f"OOB Score            : {model.oob_score_:.4f}")
# print(f"Accuracy Score       : {accuracy_score(y_test, y_pred2):.4f}")
# print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred2)}")
# print(f"Precision Score      : {precision_score(y_test, y_pred2):.4f}")
# print(f"F1 Score              : {f1_score(y_test, y_pred2):.4f}")



# log_reg_score = {ml_models,operation,log_reg_acc,log_reg_precision,log_reg_f1}
#
# decision_tree_score = {ml_models,operation,decision_tree_acc,decision_tree_precision,decision_tree_f1}
#
# random_forest_score = {ml_models,operation,random_forest_acc,random_forest_precision,random_forest_f1}

print("\nLogistic regression accuracy:",tr_log_reg_acc)
print("\nLogistic regression precision:",tr_log_reg_precision)
print("\nLogistic regression F1-score:",tr_log_reg_f1)
print("\nDecision trees accuracy:",tr_decision_tree_acc)
print("\nDecision trees precision",tr_decision_tree_precision)
print("\nDecision trees F1-score:",tr_decision_tree_f1)
print("\nRandom forest accuracy:",tr_random_forest_acc)
print("\nRandom forest precision",tr_random_forest_precision)
print("\nRandom forest F1-score:",tr_random_forest_f1)

tr_score_data = []
experiments = ['Scaled Data', 'Outlier Removal', 'Resampling']

for i, exp in enumerate(experiments):
    tr_score_data.append({
        'Experiment': exp,
        'Model': 'Logistic Regression',
        'Accuracy': tr_log_reg_acc[i],
        'Recall': tr_log_reg_recall[i],
        'Precision': tr_log_reg_precision[i],
        'F1': tr_log_reg_f1[i]
    })
    tr_score_data.append({
        'Experiment': exp,
        'Model': 'Decision Tree',
        'Accuracy': tr_decision_tree_acc[i],
        'Recall': tr_decision_tree_recall[i],
        'Precision': tr_decision_tree_precision[i],
        'F1': tr_decision_tree_f1[i]
    })
    tr_score_data.append({
        'Experiment': exp,
        'Model': 'Random Forest',
        'Accuracy': tr_random_forest_acc[i],
        'Recall': tr_random_forest_recall[i],
        'Precision': tr_random_forest_precision[i],
        'F1': tr_random_forest_f1[i]
    })

tr_score_table = pd.DataFrame(tr_score_data)
print(tr_score_table)
tr_score_table.to_csv("TrainDataPre_model_scores.csv", index=False)

overall_score_table = pd.concat([score_table,tr_score_table],axis=0)
overall_score_table.insert(0, 'Data chosen', ['Entire Data'] * 9 + ['Training Data'] * 9)
overall_score_table.to_csv("OverallDataPre_model_scores.csv", index=False)

#======================================================================================================================
#HYPERPARAMETER TUNING
"""
Based on the evaluation metrics of different data transformation methods, resampling on training data performs better when compared across models.
Therefore for hyperparameter tuning I will choose training data + resampling
NOTE : Outlier removal seems to worsen the evaluation scores, therefore I decided to skip resampling and outlier removal mixing.

*As we continue down, the training data have undergone resampling while testing data remains untouched.
"""

# Standardize Features
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

#LOGISTIC REGRESSION
#===============================
param_dist = {
    "penalty": ["l1", "l2", "elasticnet", None],  # Regularisation
    "C": [1, 0.1, 0.01],                   #
    "solver": ["lbfgs", "liblinear", "newton-cg", "sag", "saga"],            # Minimum number of samples required to split a node
    "max_iter": [100, 1000, 2500, 5000],              # Minimum number of samples required at a leaf node
}

lr_model = LogisticRegression()

# RandomizedSearchCV setup
# - cv=5 means 5-fold cross-validation
# - n_iter=20 means test 20 random combinations from param_dist
# - scoring='accuracy' means we'll optimize for accuracy
random_search = RandomizedSearchCV(
    estimator=lr_model,
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    verbose=2,
    random_state=42
)

random_search.fit(X_train_scaled, y_train)

# Print the best parameters found
print("\nBest LR Hyperparameters from RandomizedSearchCV:")
print(random_search.best_params_)

# Get the Best model
best_lr_model = random_search.best_estimator_

# Use the best model to predict on the test set
y_pred_best = best_lr_model.predict(X_test_scaled)

print("\nLogistic Regression Model Performance with Best Hyperparameters:")
print(f"Accuracy Score       : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred_best)}")
print(f"Recall               : {recall_score(y_test, y_pred_best)}")
print(f"Precision Score      : {precision_score(y_test, y_pred_best):.4f}")
print(f"F1 Score             : {f1_score(y_test, y_pred_best):.4f}")

#DECISION TRESS
#===============================
param_dist = {
    "max_depth": [None, 5, 10, 20, 30],         # Maximum depth of the tree (None = nodes expanded until all leaves are pure)
    "min_samples_split": [2, 5, 10],            # Minimum number of samples required to split a node
    "min_samples_leaf": [1, 2, 4],              # Minimum number of samples required at a leaf node
    "max_features": ["sqrt", "log2", None],     # Number of features to consider when looking for best split
}

dt_model = DecisionTreeClassifier()

# RandomizedSearchCV setup
# - cv=5 means 5-fold cross-validation
# - n_iter=20 means test 20 random combinations from param_dist
# - scoring='accuracy' means we'll optimize for accuracy
random_search = RandomizedSearchCV(
    estimator=dt_model,
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    verbose=2,
    random_state=42
)


random_search.fit(X_train_scaled, y_train)

# Print the best parameters found
print("\nBest DT Hyperparameters from RandomizedSearchCV:")
print(random_search.best_params_)

# Get the Best model
best_dt_model = random_search.best_estimator_

# Use the best model to predict on the test set
y_pred_best = best_dt_model.predict(X_test_scaled)

print("\nDecision Tree Model Performance with Best Hyperparameters:")
print(f"Accuracy Score       : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred_best)}")
print(f"Recall               : {recall_score(y_test, y_pred_best)}")
print(f"Precision Score      : {precision_score(y_test, y_pred_best):.4f}")
print(f"F1 Score             : {f1_score(y_test, y_pred_best):.4f}")

#RANDOMN FORESTS
#===============================

param_dist = {
    "n_estimators": [100, 200, 300, 400, 500],  # Number of trees in the forest
    "max_depth": [None, 5, 10, 20, 30],         # Maximum depth of the tree (None = nodes expanded until all leaves are pure)
    "min_samples_split": [2, 5, 10],            # Minimum number of samples required to split a node
    "min_samples_leaf": [1, 2, 4],              # Minimum number of samples required at a leaf node
    "max_features": ["sqrt", "log2", None],     # Number of features to consider when looking for best split
    "bootstrap": [True]                  # Whether bootstrap samples are used when building trees
}

# Initialize the Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42, oob_score=True)

# RandomizedSearchCV setup
# - cv=5 means 5-fold cross-validation
# - n_iter=20 means test 20 random combinations from param_dist
# - scoring='accuracy' means we'll optimize for accuracy
random_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    verbose=2,
    random_state=42
)

# Fit RandomizedSearchCV on the training data
random_search.fit(X_train_scaled, y_train)

# Print the best parameters found
print("\nBest Hyperparameters from RandomizedSearchCV:")
print(random_search.best_params_)

# Get the Best model
best_rf_model = random_search.best_estimator_

# OOB score of the best model
print(f"\nOOB Score (Best Model): {best_rf_model.oob_score_:.4f}")

# Use the best model to predict on the test set
y_pred_best = best_rf_model.predict(X_test_scaled)

# Evaluate performance on test set
print("\nRandom Forest Model Performance with Best Hyperparameters:")
print(f"Accuracy Score       : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Confusion Matrix     :\n{confusion_matrix(y_test, y_pred_best)}")
print(f"Recall               : {recall_score(y_test, y_pred_best)}")
print(f"Precision Score      : {precision_score(y_test, y_pred_best):.4f}")
print(f"F1 Score             : {f1_score(y_test, y_pred_best):.4f}")

"""
Among the model after hyperparameter tuning, 
Random Forest model showed the highest: 
Accuracy - 0.9737
Recall - 0.9767
Since breast cancer data, recall needs to be given importance as False negatives can be high risk, while false positive pose only low risk 
"""