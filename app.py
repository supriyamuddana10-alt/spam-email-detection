
import streamlit as st
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Sample training data
messages = [
    "Congratulations you won a free prize",
    "Claim your free cash reward now",
    "You have won a lottery",
    "Click here to claim your gift",
    "Win money now",
    "Limited offer buy now",
    "Free entry in a competition",
    "Get a free mobile phone",
    "Hello, how are you?",
    "Please call me when you are free",
    "Are we meeting tomorrow?",
    "Your assignment is ready",
    "Let's have lunch today",
    "Thank you for your help",
    "The meeting is scheduled for Monday",
    "Please send me the project file"
]

labels = [
    "Spam", "Spam", "Spam", "Spam",
    "Spam", "Spam", "Spam", "Spam",
    "Not Spam", "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam", "Not Spam"
]

# Create machine learning pipeline
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(messages, labels)

# Streamlit interface
st.set_page_config(page_title="Spam Email Detection", page_icon="📧")

st.title("📧 Spam Email Detection")
st.write("Enter a message to check whether it is Spam or Not Spam.")

user_message = st.text_area("Enter your message:")

if st.button("Check Message"):
    if user_message.strip():
        prediction = model.predict([user_message])[0]

        if prediction == "Spam":
            st.error("⚠️ This message is classified as SPAM!")
        else:
            st.success("✅ This message is classified as NOT SPAM!")
    else:
        st.warning("Please enter a message.")
