import gradio as gr
import pickle

model = pickle.load(open("spam_model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

def detect_spam(email):

    email_vector = vectorizer.transform([email])

    result = model.predict(email_vector)

    return result[0]

app = gr.Interface(
    fn=detect_spam,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Enter email text"
    ),
    outputs="text",
    title="Spam Email Detector"
)

app.launch()
