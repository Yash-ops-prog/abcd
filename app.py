
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf

# Load the scaler and the model
try:
    scaler = joblib.load('scaler.pkl')
    model = tf.keras.models.load_model('neural_network_model.h5')
except Exception as e:
    st.error(f"Error loading model or scaler: {e}")
    st.stop()

st.title('Insurance Charges Prediction')
st.write('Enter the details below to predict the insurance charges.')

# Input fields
age = st.slider('Age', 18, 65, 30)
sex = st.radio('Sex', ['Female', 'Male'])
bmi = st.slider('BMI', 15.0, 50.0, 25.0)
children = st.slider('Number of Children', 0, 5, 1)
smoker = st.radio('Smoker', ['No', 'Yes'])
region = st.selectbox('Region', ['Southwest', 'Southeast', 'Northwest', 'Northeast'])

# Preprocess input data
def preprocess_input(age, sex, bmi, children, smoker, region):
    # Create a DataFrame from inputs
    data = {
        'age': [age],
        'bmi': [bmi],
        'children': [children],
        'sex_male': [1 if sex == 'Male' else 0],
        'smoker_yes': [1 if smoker == 'Yes' else 0],
        'region_northwest': [1 if region == 'Northwest' else 0],
        'region_southeast': [1 if region == 'Southeast' else 0],
        'region_southwest': [1 if region == 'Southwest' else 0]
    }
    df = pd.DataFrame(data)

    # The order of columns must match the training data after one-hot encoding
    # This is based on the X.columns after get_dummies with drop_first=True
    # age, bmi, children, sex_male, smoker_yes, region_northwest, region_southeast, region_southwest
    # The dummy variables created by get_dummies with drop_first=True would have 'sex_female' and 'smoker_no' dropped
    # and 'region_northeast' dropped. So we only include the 'true' columns.

    # Manually ensure the column order for consistent scaling
    # Note: If X (the original dataframe before scaling) was available, we could do:
    # X_original_cols = ['age', 'bmi', 'children', 'sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest']
    # df = df[X_original_cols]
    # For now, rely on explicit ordering based on prior analysis.
    
    # Scale numerical features
    # Ensure only numerical features get scaled if you had mixed types in original `X` passed to scaler
    # However, since X was entirely numerical after one-hot encoding, we can scale the whole df.
    scaled_data = scaler.transform(df)
    return scaled_data

if st.button('Predict Charges'):
    processed_data = preprocess_input(age, sex, bmi, children, smoker, region)
    prediction = model.predict(processed_data)[0][0]
    st.success(f'Predicted Insurance Charges: ${prediction:,.2f}')
