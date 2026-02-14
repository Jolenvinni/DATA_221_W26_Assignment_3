"""
Question 3

Load kidney disease.csv into a pandas DataFrame. Create a feature matrix X that contains all
columns except classification. Create a label vector y using the classification column.
Then split the dataset into:
• Training data (70%)
• Testing data (30%)
Use train test split with a fixed random state.
After performing the split, write comments in your code explaining:
• Why we should not train and test a model on the same data
• What the purpose of the testing set is

"""
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

kidney_disease_dataframe = pd.read_csv("kidney_disease.csv")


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





feature_matrix = kidney_disease_dataframe.drop("classification", axis = 1)
target_label = kidney_disease_dataframe["classification"]

feature_matrix_train, feature_matrix_test, target_label_train, target_label_test = (
    train_test_split(feature_matrix, target_label, test_size=0.3, random_state=2006))

kidney_disease_dataframe.info()
