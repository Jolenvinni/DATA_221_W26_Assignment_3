"""
Question 2

Using the same dataset (crime.csv) and the column ViolentCrimesPerPop, create two plots using
matplotlib: First, create a histogram that shows how the values are distributed. Second, create
a box plot for the same data.
Each plot must include:
• A clear title
• X-axis label
• Y-axis label
After generating the plots, write comments in your code describing:
• What the histogram shows about how the data values are spread
• What the box plot shows about the median
• Whether the box plot suggests the presence of outliers
Your explanations should be 5–7 sentences total, written as comments.

"""
import pandas as pd

import matplotlib.pyplot as plt

crime1_dataframe = pd.read_csv("crime1.csv", delimiter=",")
crime_rates = crime1_dataframe["ViolentCrimesPerPop"]

plt.hist(crime_rates, bins = 10, edgecolor =
"white")
plt.xlabel('ViolentCrimesPerPop')
plt.ylabel('Frequency')
plt.title('Histogram of ViolentCrimesPerPop')
plt.show()

plt.boxplot(crime_rates)
plt.xlabel('Value')
plt.ylabel('ViolentCrimesPerPop')
plt.title('Box Plot of ViolentCrimesPerPop')
plt.show()

#HISTOGRAM
#The values in histogram skew to the right and are various as they distribute across the entire plot ranging from around 0.02 to 1.0.
#The frequency of values peak around 0.2 and diminishes until 0.8, but it increases considerably until 1.0 which may be considered a minor peak.

#BOX PLOT
#The boxplot shows that the median is close to 0.4, and it is closer to the bottom of the box.
#Since the box represents the middle 50 percent of the data we can say that the median value is less than 50 percent of the data.
#Outliers in the boxplot would be represented as points beyond lines at the top and bottom. Since there are none then this box plot does not suggest any outliers.