import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

import streamlit as st
data = pd.read_csv('C:\\Users\\Dell\\OneDrive\\Desktop\\python\\spam.csv')

data.drop_duplicates(inplace=True)
data['category'] = data['Category'].replace(['ham','spam'], ['Not Spam','Spam'])

mess = data['Message']

cat = data['category']

(mess_train, mess_test, cat_train, cat_test) = train_test_split(mess, cat, test_size=0.2, random_state=42)

cv =CountVectorizer(stop_words='english')

features=cv.fit_transform (mess_train)

#creating model

model=MultinomialNB()
model.fit(features,cat_train)
#testing
feature_test = cv.transform(mess_test)
print(model.score(feature_test,cat_test))
#prediction
def predict(message):
	# transform returns a sparse matrix compatible with the trained model
	input_message = cv.transform([message])
	# predict and return label
	result = model.predict(input_message)
	return result


st.header('Email Spam detection')
input_mess = st.text_input('Enter Message Here')

if st.button('Validate'):
    if input_mess.strip():
        output = predict(input_mess)
        st.write(f"**Prediction:** {output}")
    else:
        st.warning("Please enter a message")

# Test example
st.subheader("Test Example")
test_output = predict('congratulations, you won lottery')
st.write(f"**Test Result:** {test_output}")











