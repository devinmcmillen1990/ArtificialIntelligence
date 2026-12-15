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

    ########################
    # Initializing the ANN
    ########################

if DEBUG: print(f'\nInitializing Artificial Nerual Network\n')

ann = tf.keras.models.Sequential()

    ###############################################
    # Adding the Input Layer and 1st Hidden Layer
    ###############################################

if DEBUG: print(f'\nCreating Input Layer and First Hidden Layer with 6 Neurons and ReLU Activation.\n')

# Hidden Layer 1 - 6 Neurons with Rectifier activation
ann.add(tf.keras.layers.Dense(units=6, activation='relu'))

    ###########################
    # Adding 2nd Hidden Layer
    ###########################

if DEBUG: print(f'\nCreating Second Hidden Layer with 6 Neurons and ReLU Activation.\n')
    
# Hidden Layer 2 - 6 Neurons with Rectifier activation
ann.add(tf.keras.layers.Dense(units=6, activation='relu'))

    ########################
    # Adding Output Layer
    ########################

if DEBUG: print(f'\nCreating Output Layer with 1 Neurons and Sigmoid Activation.\n')

# Output Layer has 1 Neuron for the boolean Exit prediction with _ activation
# Sigmoid will not only output the 1 or 0 for the output but also a probability that they will exit.
ann.add(tf.keras.layers.Dense(units=1, activation='sigmoid'))

################################
# Phase 3 - Training the ANN   #
################################

    ###########################
    # Compiling the ANN
    ###########################

if DEBUG: print('\nCompiling the ANN for binary classification with Adam.\n')

# compile() configures training. fit() uses these settings to learn the weights.
# Adam updates the weights to reduce the loss. It adapts each weight's update size
# using recent gradients, which makes it a practical starting optimizer.
# Binary cross-entropy fits this task because Exited is a 0/1 label and the sigmoid
# predicts the probability of class 1. Confident wrong predictions get a larger loss.
# Accuracy reports the fraction of correct class predictions at a 0.5 threshold.
# The loss guides weight updates, while accuracy is a metric we can read as a percentage.
ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    ########################################
    # Training the ANN on the Training Set
    ########################################

if DEBUG: print('\nTraining the ANN on the training set.\n')

# x_train holds the input features, and y_train holds the matching Exited labels.
# A batch of 32 rows contributes to one weight update. This is a common starting
# size that lets the model update frequently while processing several rows at once.
# One epoch is one pass through the training set. The course uses 100 passes as
# a starting point. Longer training can overfit and hurt performance on unseen rows.
# The loss and accuracy shown here are training metrics. The test rows are used later.
ann.fit(x_train, y_train, batch_size=32, epochs=100)

###############################################################
# Phase 4 - Making the Predictions and Evaluating the Model   #
###############################################################

    ################################################
    # Predicting the result of a single observation
    ################################################

'''
Prediction for Customer:

Geography: France
Credit Score: 600
Gender: Male
Age: 40 years old
Tenure: 3 Years
Balance: $60,000
Number of Products: 2
Does the customer have a credit card? : Yes
Is the customer an active member? : Yes
Estimated Salary: $50,000

Question: Should we say goodbye to the customer?
'''
# France was encoded to 1.0, 0.0, 0.0, so the first 3 rows are the Geographic encoding
# Gender was encoded 1 for Male
probability_of_exit = ann.predict(sc.transform([[1,0,0, 600, 1, 40, 3, 60000, 2, 1, 1, 50000]]))
print(f'Probability Customer will Exit = {probability_of_exit}')
if probability_of_exit > 0.5:
    print('Customer will Exit')
else:
    print('Customer will NOT Exit')

    ################################################
    # Predicting Test Results
    ################################################

