import numpy as np
import pandas as pd
import tensorflow as tf

DEBUG = True  # Print a summary after each preprocessing step.

if DEBUG:
    print(f'TensorFlow version: {tf.__version__}')

################################
# Phase 1 - Data Preprocessing #
################################

    ##############
    # Import Data
    ##############

# Run from the repository root so this relative path points to the course CSV.
dataset_path = './001_artificial_neural_network/.dataset/Part1_ArtificialNeuralNetwork/Churn_Modelling.csv'

if DEBUG:
    print(f'\nLoading dataset: {dataset_path}')

dataset = pd.read_csv(dataset_path)

# x holds the input features, from CreditScore through EstimatedSalary.
# Skip the row number, customer ID, surname, and Exited column.
x = dataset.iloc[:, 3:-1].values

# y holds the target to predict, Exited (0 = stayed, 1 = left).
y = dataset.iloc[:, -1].values

if DEBUG:
    print(f'Input features (x): {x.shape[0]:,} customers, {x.shape[1]} columns')
    print(f'Feature columns: {dataset.columns[3:-1].tolist()}')
    print(f'Target (y): {y.size:,} Exited labels (0 = stayed, 1 = left)')


    ##############################
    # Encoding categorical data
    ##############################

# Encode categorical inputs as numbers.
# The course fits these encoders before splitting. To avoid test data influencing
# preprocessing, split first, fit on training rows, and reuse the encoders on test rows.

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

# Gender column encoding

# Gender is at index 2 (the third input column). Map its two categories to 0 and 1.
# LabelEncoder is designed for target labels. OrdinalEncoder is designed for input features.
x[:, 2] = le.fit_transform(x[:, 2])

if DEBUG:
    print(f'\nGender encoding (code to category): {dict(enumerate(le.classes_.tolist()))}')

# Geography column encoding

# Replace Geography at index 1 with one 0/1 indicator column per country.
# The indicators appear first in x, followed by the remaining input columns.
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])], remainder='passthrough')
x = np.array(ct.fit_transform(x))

if DEBUG:
    print('Geography indicator columns, in order:')
    print(ct.named_transformers_['encoder'].categories_[0].tolist())
    print(f'Features per customer after encoding: {x.shape[1]}')


    #######################################################
    # Splitting the dataset into Training and Test sets
    #######################################################

# The ANN will learn from the training rows. The held-out test rows will be
# used to evaluate its predictions.
from sklearn.model_selection import train_test_split
# Shuffle features and labels together to preserve each customer's outcome.
# test_size=0.2 reserves 20% for testing. random_state=0 makes the split repeatable.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

if DEBUG:
    print('\nTrain/test split (feature shape, number of labels)')
    print(f'  Training: {x_train.shape}, {y_train.size:,} labels')
    print(f'  Test:     {x_test.shape}, {y_test.size:,} labels')


    ###################
    # Feature Scaling
    ###################

# Standardize each input column to put features like Age and Balance on comparable scales.
# This exercise scales every input column, including the encoded 0/1 columns.
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
# Fit learns each column's mean and standard deviation from the training rows.
# Transform subtracts the learned mean and divides by the learned standard deviation.
x_train = sc.fit_transform(x_train)
# Reuse the training statistics on the held-out test rows. The 0/1 target labels stay as-is.
x_test = sc.transform(x_test)

if DEBUG:
    print('\nFeature scaling: applied training means and standard deviations to both sets.')
    print('Nonconstant training features now have mean about 0 and standard deviation about 1.')
    print('Test features use the same scale, so their own averages and spread can differ.')
    print('\nData preprocessing complete.')


################################
# Phase 2 - Building the ANN   #
################################

