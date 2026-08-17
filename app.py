import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris

st.title("Iris Flower Prediction")

# Load data
iris = load_iris()

# Train model
model = DecisionTreeClassifier()
model.fit(iris.data, iris.target)

# Input
sepal_length = st.number_input("Sepal Length", value=5.0)
sepal_width = st.number_input("Sepal Width", value=3.0)
petal_length = st.number_input("Petal Length", value=1.5)
petal_width = st.number_input("Petal Width", value=0.2)

if st.button("Predict"):
    data = [[sepal_length, sepal_width, petal_length, petal_width]]

    prediction = model.predict(data)

    st.success(f"Predicted flower: {iris.target_names[prediction[0]]}")