"""
Question 1

Load crime.csv into a pandas DataFrame. Focus on the column ViolentCrimesPerPop. Using
Python, compute and print the following statistical measures for this column:
• Mean
• Median
• Standard deviation
• Minimum value
• Maximum value
After computing these values, write comments in your code (using #) answering the following:
• Compare the mean and median. Does the distribution look symmetric or skewed? Explain
briefly.
• If there are extreme values (very large or very small), which statistic is more affected: mean
or median? Explain why.

"""
import pandas as pd
import numpy as np

crime1_dataframe = pd.read_csv("crime1.csv", delimiter=",")

def data_extractor(data_frame):
    ViolentCrimesPerPop_mean = crime1_dataframe["ViolentCrimesPerPop"].mean()
    ViolentCrimesPerPop_median = crime1_dataframe["ViolentCrimesPerPop"].median()
    ViolentCrimesPerPop_standard_deviation = np.std(crime1_dataframe["ViolentCrimesPerPop"])
    ViolentCrimesPerPop_minimum_value = min(crime1_dataframe["ViolentCrimesPerPop"])
    ViolentCrimesPerPop_maximum_value = max(crime1_dataframe["ViolentCrimesPerPop"])

    return (f"Mean: {ViolentCrimesPerPop_mean}\nMedian: {ViolentCrimesPerPop_median}\nStandard deviation: {ViolentCrimesPerPop_standard_deviation}"
            f"\nMinimum value: {ViolentCrimesPerPop_minimum_value}\nMaximum value: {ViolentCrimesPerPop_maximum_value}")

print(data_extractor(crime1_dataframe))

#DISTRIBUTION BASED ON MEAN AND MEDIAN
#Based on the mean and median of the data, the distribution is skewed because the mean is higher than the median.
#It would be symmetric if the mean was approximately equal to the median.

#MEAN VERSUS MEDIAN.
#Extreme values also known as outliers affect the mean more than the median, this is because the mean is calculated average of all the data points
#while the median is simply the middle data point amongst all data points.

