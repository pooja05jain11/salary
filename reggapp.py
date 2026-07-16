import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

model = tf.keras.models.load_model('regression_model.h5')

with open('onehotencoder.pkl', 'rb') as f:
    onehotencoder = pickle.load(f)

with open('label.pkl', 'rb') as f:
    label = pickle.load(f)

with open('scaler1.pkl', 'rb') as f:
    scaler1 = pickle.load(f)

st.title('Customer Churn Regression Prediction')

st.write('Please enter the following details')
credit_score = st.number_input('Credit Score')
age = st.slider('Age', 18, 92)
tenure = st.slider('Tenure',0,10)
balance = st.number_input('Balance')
NumOfProducts = st.slider('Number of Products',1,4)
HasCrCard = st.selectbox('Has Card',['0','1'])
IsActiveMember = st.selectbox('Is active member',['0','1'])
Exited = st.selectbox('Exited', [0,1])
Gender1 = st.selectbox('Gender1', label.classes_)
Geography = st.selectbox('Geography', onehotencoder.categories_[0])

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Age': [age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[NumOfProducts],
    'HasCrCard':[HasCrCard],
    'IsActiveMember':[IsActiveMember],
    'Exited': [Exited],
    'Gender1': [label.transform([Gender1])[0]]
})

geo_encoded_df = pd.DataFrame(onehotencoder.transform([[Geography]]).toarray(),
                              columns=onehotencoder.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data, geo_encoded_df], axis=1)
scaled_input_data = scaler1.transform(input_data)

prediction = model.predict(scaled_input_data)

st.write("Predicted Salary:", prediction)