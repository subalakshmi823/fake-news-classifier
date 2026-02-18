from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        news = request.form["news"]
        transformed_news = vectorizer.transform([news])
        result = model.predict(transformed_news)[0]

        if result == 1:
            prediction = "Real News ✅"
        else:
            prediction = "Fake News ❌"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
