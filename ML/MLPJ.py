
import streamlit as st
import pickle

model=pickle.load(open("spam_model.pkl","rb"))
vectorizer=pickle.load(open("vectorizer.pkl","rb"))

st.title("Spam Email Detector")

message=st.text_area("Enter email text")

if st.button("Check"):

    email_vector=vectorizer.transform([message])

    result=model.predict(email_vector)

    st.success(result[0])
