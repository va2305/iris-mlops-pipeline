#Import required libraries 
import pandas as pd #Data Manipulation & Analysis
from sklearn.model_selection import train_test_split #split dataset into Training & Testing
from sklearn.linear_model import LogisticRegression #ML model used for classification tasks
from sklearn.metrics import accuracy_score #evaluate the classification model
from sklearn.datasets import load_iris #import datasets
import joblib #save & load trained ML models

def train_and_save_model(random_state = 42, C_param= 1.0):
    #Load data
    iris = load_iris(as_frame=True) #load built in dataset provided by scikit-learn
    df = iris.frame
    X = df[iris.feature_names] #input features & extracts only feature columns
    y = df['target'] #dependent variables

    #Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    #Train model
    model = LogisticRegression(C=C_param, max_iter=200) #creates instance & model will be trained using training data
    model.fit(X_train,y_train) #train the model

    #Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy:.4f}")

    #Save Model (for deployment later)
    joblib.dump(model, 'model.joblib')

    return accuracy

if __name__ == "__main__":
    train_and_save_model()

