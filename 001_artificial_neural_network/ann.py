import numpy as np
import pandas as pd
import tensorflow as tf

DEBUG = True

if DEBUG: 
    print('\nLibrary Versions')
    print(f'Tensor Flow Version - {tf.__version__}')
    print()

################################
# Phase 1 - Data Preprocessing #
################################

dataset_path = './001_artificial_neural_network/.dataset/Part1_ArtificialNeuralNetwork/Churn_Modelling.csv'

if DEBUG: print(f'Importing dataset {dataset_path}')

dataset = pd.read_csv(dataset_path)

# Take all columns starting from index 3 (starting with CreditScore) to the column before the end (skip Exited)
# x is the Matrix of Feature
x = dataset.iloc[:, 3:-1].values

# Takes only the last column of the dataset (Exited)
# y is the dependent values (whether the customer left the bank or stayed)
y = dataset.iloc[:, -1].values

if DEBUG: 
    print('\nx - Matrix of Features (Import State)')
    print(f'{x}\n')
    print('\ny - Dependent Values')
    print(f'{y}\n')

# Encoding categorical data

# Label encoding of the gender cells
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

# Gender is categorical data found on column 2 in the new x matrix
x[:, 2] = le.fit_transform(x[:, 2])

if DEBUG: 
    print('\nx - Encoded Gender Column (column 2 in x)')
    print(f'{x}\n')

# Geography column encoding

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])], remainder='passthrough')
x = np.array(ct.fit_transform(x))

if DEBUG: 
    print('\nx - Encoded Geography Column (column 1 in x)')
    print(f'{x}\n')


# Splitting the dataset into Training set and Test set


from sklearn.model_selection import train_test_split
# This shuffles the 10,000 customer rows and keeps each row paired with its "Exited" label.
# test_size=0.2 sets aside 20%
# random_state=0 gives you the same split each time you run it on the same data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

if DEBUG:
    print('Splitting the dataset into training and test sets')


# Feature Scaling

# Since "Age" is measured in tens of years, while "Balance" can be tens of thousands, we need to get these inputs on comparable scales.
from sklearn.preprocessing import StandardScaler
# StandardScaler applies a standard scaling for each feature.
sc = StandardScaler()
# learns each column's mean and standard deviation, then scales the training inputs
x_train = sc.fit_transform(x_train)
# reuses those training statistics, so the network sees inputs on the same scale during evaluation.
# The "y" values stay 0 or 1 because they're the outcomes the network is learning to predict.
x_test = sc.transform(x_test)

if DEBUG:
    print('Feature Scaling applied to training and test sets.')
    print('\nData Preprocessing Phase is complete')


################################
# Phase 2 - Building the ANN   #
################################

