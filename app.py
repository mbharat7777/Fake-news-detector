from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        title = request.form['title']
        text = request.form['text']
        content = title + " " + text
        content_vec = vectorizer.transform([content])
        pred = model.predict(content_vec)[0]
        prediction = f'This news is: {pred.upper()}'
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
