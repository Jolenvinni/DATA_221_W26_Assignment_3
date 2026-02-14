"""
Question 5

Using the same training and testing data, train multiple KNN models using different values of k.
Train models for:
k = 1, 3, 5, 7, 9
For each value of k, compute the test accuracy and store the results. Create a small table
showing each value of k and its corresponding accuracy.
Identify which value of k gives the highest test accuracy.
Finally, write comments in your code (3–5 sentences) explaining:
• How changing k affects the behavior of the model
• Why very small values of k may cause overfitting
• Why very large values of k may cause underfitting

"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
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


accuracy_list = []

for num_neighbors in [1, 3, 5, 7, 9]:
    knn_model = KNeighborsClassifier(n_neighbors=num_neighbors)
    knn_model.fit(features_train, labels_train) # Train model

    predicted_labels = knn_model.predict(features_test) # Prediction
    accuracy = accuracy_score(labels_test, predicted_labels)
    accuracy_list.append(f"k value {num_neighbors} with accuracy of {accuracy}")

print(accuracy_list)

#THE INFLUENCE OF K VALUES ON MODEL BEHAVIOR
#You can think of k as the quantity of "references" the model uses for making predictions.
#When you have a small k, for example k = 1, the model only has one reference to base its predictions on. This causes overfitting since the model would just be memorizing the singular reference and so if you apply the model on any other data it would fail to accurately predict.
#When you have a large k, for example k = 1000, more does not mean better. Having a large k causes underfitting because with so many references the model just generalizes and becomes imprecise, failing to accurately predict as well.