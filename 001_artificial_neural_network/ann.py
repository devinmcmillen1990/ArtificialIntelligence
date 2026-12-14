import numpy as np
import pandas as pd
import tensorflow as tf

DEBUG = False

if DEBUG:
    print(f'Tensor Flow Version - {tf.__version__}')

################################
# Phase 1 - Data Preprocessing #
################################

# Importing the dataset

dataset = pd.read_csv('./001_artificial_neural_network/.dataset/Part1_ArtificialNeuralNetwork/Churn_Modelling.csv')

# Take all columns starting from index 3 (starting with CreditScore) to the column before the end (skip Exited)
x = dataset.iloc[:, 3:-1].values

if DEBUG:
    print(x)

# Takes only the last column of the dataset (Exited)
y = dataset.iloc[:, -1].values

if DEBUG:
    print(y)

# Encoding categorical data