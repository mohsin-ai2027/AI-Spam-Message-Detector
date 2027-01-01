import streamlit as st
import pickle

st.set_page_config(page_title="AI Spam Message Detector")

st.title("AI Spam Message Detector")
st.write("Check whether a message is Spam or Not Spam.")

try:
    model = pickle.load(open("spam_model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

    message = st.text_area("Enter your message:")

    if st.button("Check Message"):
        if message.strip():
            data = vectorizer.transform([message])
            prediction = model.predict(data)

            if str(prediction[0]).strip().lower() == "spam":
                st.error("SPAM MESSAGE!")
            else:
                st.success("NOT SPAM")
        else:
            st.warning("Please enter a message.")

except FileNotFoundError:
    st.error("Model files are missing.")