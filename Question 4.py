"""
Question 4

Using the training and testing data from Question 3, train a K-Nearest Neighbors classifier. Set
the number of neighbors to k = 5. Train the model using the training data. Then use the trained
model to predict the labels of the test data.
After making predictions:
• Compute and display the confusion matrix
• Compute and print Accuracy
• Compute and print Precision
• Compute and print Recall
• Compute and print F1-score
Then write comments in your code (5–7 sentences) explaining:
• What True Positive, True Negative, False Positive, and False Negative mean in the context
of kidney disease prediction
• Why accuracy alone may not be enough to evaluate a classification model
• Which metric is most important if missing a kidney disease case is very serious, and why

"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import numpy as np

kidney_disease_dataframe = pd.read_csv("kidney_disease.csv")

#====================================================================================
#Preprocessor

binary_map = {
    "yes": 1,
    "no": 0,
    "good": 1,
    "poor": 0,
    "ckd": 1,
    "notckd": 0,
    "normal": 1,
    "abnormal": 0,
    "present": 1,
    "notpresent": 0
}

for column in kidney_disease_dataframe.columns:
    if kidney_disease_dataframe[column].dtype == 'object':
        kidney_disease_dataframe[column] = kidney_disease_dataframe[column].str.strip()


for column in kidney_disease_dataframe.columns:

    kidney_disease_dataframe[column] = kidney_disease_dataframe[column].replace('?', np.nan)

    kidney_disease_dataframe[column] = kidney_disease_dataframe[column].fillna(
        kidney_disease_dataframe[column].mode()[0]
    )


for column in kidney_disease_dataframe.columns:
    for cell in range(len(kidney_disease_dataframe)):
        value = kidney_disease_dataframe.loc[cell, column]


        if isinstance(value, str):
            value = value.strip()


            if value in binary_map:
                kidney_disease_dataframe.loc[cell, column] = binary_map[value]

            elif value.replace('.', '', 1).isdigit():
                kidney_disease_dataframe.loc[cell, column] = float(value)


for column in kidney_disease_dataframe.columns:
    kidney_disease_dataframe[column] = pd.to_numeric(kidney_disease_dataframe[column], errors='coerce')
#====================================================================================


feature_matrix = kidney_disease_dataframe.drop("classification", axis = 1)
target_label = kidney_disease_dataframe["classification"]

features_train, features_test, labels_train, labels_test = (
    train_test_split(feature_matrix, target_label, test_size=0.3, random_state=2006))


knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(features_train,labels_train)

predicted_labels = knn_model.predict(features_test)


confusion_matrix = confusion_matrix(labels_test, predicted_labels)
accuracy = accuracy_score(labels_test, predicted_labels)
precision = precision_score(labels_test, predicted_labels)
recall = recall_score(labels_test, predicted_labels)
f1 = f1_score(labels_test, predicted_labels)


print("Confusion Matrix:\n", confusion_matrix)
print("Test Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

#TRUE POSITIVE?NEGATIVES AND FALSE POSITIVES/NEGATIVES
#In the context of kidney disease prediction, a true positive would mean predicting that a patient has a kidney disease while the patient does have the disease.
#A false positive would mean predicting that a patient has a kidney disease while the patient doesn't have the disease.
#Similarly to true negatives and false negatives, true if a patient doesn't have the disease when they don't, false if a patient doesn't have the disease when they do.

#WHY ACCURACY IS NOT ENOUGH
#Accuracy is often misleading with imbalanced datasets. For example, you have a model trained in predicting event A and it measures 90% accuracy,
#it cannot predict event B which would a rarer event that of which we want to accurately predict because the model knows nothing about event B.

#MOST IMPORTANT METRIC
#For predicting kidney diseases, recall is the most important metric since it measures the amount of true positives identified.
#It is synonymously the measure of false negatives, if the model has a poor recall metric it would predict patients with disease and are needing urgent care to be healthy.