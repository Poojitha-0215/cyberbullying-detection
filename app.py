import re
import string
import pickle
import os
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

app = Flask(__name__, static_folder="static")

MODEL_PATH = "model.pkl"

TRAINING_DATA = [
    ("you are so stupid and ugly nobody likes you", 1),
    ("kill yourself loser", 1),
    ("i hate you so much you worthless piece of garbage", 1),
    ("nobody wants you here go away forever", 1),
    ("you are fat and disgusting", 1),
    ("you should just disappear nobody cares about you", 1),
    ("idiot moron dumb stupid useless", 1),
    ("you are the worst person alive", 1),
    ("everyone hates you and you know it", 1),
    ("go die in a hole you pathetic loser", 1),
    ("you are so dumb how do you even function", 1),
    ("freak weirdo nobody wants you around", 1),
    ("you are absolutely disgusting inside and out", 1),
    ("shut up nobody asked for your opinion loser", 1),
    ("you are a waste of space and air", 1),
    ("your face is hideous no wonder you have no friends", 1),
    ("why are you even alive seriously", 1),
    ("you are mentally retarded and everyone knows it", 1),
    ("get lost you ugly piece of trash", 1),
    ("you will never be good enough for anyone", 1),
    ("stop breathing you oxygen thief", 1),
    ("everyone is laughing at you behind your back", 1),
    ("you are a complete failure at everything", 1),
    ("nobody will ever love someone as pathetic as you", 1),
    ("i hope something terrible happens to you", 1),
    ("you are beyond worthless", 1),
    ("what a disgusting human being you are", 1),
    ("you are so annoying just stop existing", 1),
    ("report this user they are harassing me", 1),
    ("blocking you because you are toxic trash", 1),
    ("had a great day at the park today", 0),
    ("just finished reading an amazing book", 0),
    ("excited for the weekend plans", 0),
    ("happy birthday hope you have a wonderful day", 0),
    ("the weather is so nice today love it", 0),
    ("just made a delicious meal so proud", 0),
    ("thank you for your help really appreciate it", 0),
    ("congratulations on your achievement well done", 0),
    ("this movie was fantastic highly recommend", 0),
    ("spending time with family is the best", 0),
    ("good morning everyone hope you have a great day", 0),
    ("just adopted a puppy so happy right now", 0),
    ("finals are tough but i believe in you", 0),
    ("the sunset was absolutely beautiful today", 0),
    ("listening to music and relaxing", 0),
    ("started a new workout routine feeling good", 0),
    ("made new friends at the event last night", 0),
    ("coffee in the morning is pure happiness", 0),
    ("looking forward to the holidays with family", 0),
    ("just got promoted at work so excited", 0),
    ("this song really speaks to me", 0),
    ("found an amazing recipe going to try it", 0),
    ("love spending time in nature so peaceful", 0),
    ("grateful for all the good things in life", 0),
    ("studied hard and the effort is paying off", 0),
    ("anyone else love rainy days indoors", 0),
    ("great game last night team played so well", 0),
    ("just finished a challenging hike feeling accomplished", 0),
    ("support each other always kindness matters", 0),
    ("this artwork is incredible so talented", 0),
    ("you are an idiot and deserve to suffer", 1),
    ("hope your day is as awful as you are", 1),
    ("you are a burden to everyone around you", 1),
    ("no one would notice if you disappeared", 1),
    ("your parents are ashamed of you", 1),
    ("spreading lies about me is cyber harassment", 1),
    ("why do you even try you always fail anyway", 1),
    ("you are mentally ill and belong in an institution", 1),
    ("everything you do is wrong and embarrassing", 1),
    ("you are the laughingstock of the whole school", 1),
    ("just started learning guitar it is so fun", 0),
    ("volunteering at the shelter this weekend", 0),
    ("baking cookies for the neighbors", 0),
    ("finished my project ahead of deadline", 0),
    ("having a picnic with friends today", 0),
    ("learned something new and it blew my mind", 0),
    ("so thankful for kind people in my life", 0),
    ("morning run was tough but worth it", 0),
    ("reading helps me unwind after a long day", 0),
    ("movie night with the family tonight", 0),
]


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_model():
    texts, labels = zip(*TRAINING_DATA)
    texts = [clean_text(t) for t in texts]

    lr = LogisticRegression(max_iter=1000, C=1.5, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("gb", gb)],
        voting="soft"
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            min_df=1
        )),
        ("clf", ensemble)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    return pipeline, acc


def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f), None
    return build_model()


model, train_acc = load_model()


def predict(text):
    cleaned = clean_text(text)
    proba = model.predict_proba([cleaned])[0]
    label = int(np.argmax(proba))
    confidence = float(np.max(proba))

    risk_score = float(proba[1])

    if risk_score >= 0.75:
        severity = "HIGH"
    elif risk_score >= 0.45:
        severity = "MEDIUM"
    elif risk_score >= 0.20:
        severity = "LOW"
    else:
        severity = "NONE"

    toxic_words = [
        "stupid", "idiot", "ugly", "hate", "kill", "die", "loser", "worthless",
        "disgusting", "fat", "freak", "moron", "dumb", "pathetic", "trash",
        "garbage", "useless", "horrible", "retarded", "awful", "terrible"
    ]
    found_words = [w for w in toxic_words if w in cleaned.split()]

    return {
        "label": label,
        "is_bullying": bool(label),
        "confidence": round(confidence * 100, 1),
        "risk_score": round(risk_score * 100, 1),
        "severity": severity,
        "flagged_words": found_words,
        "text_length": len(text),
        "word_count": len(text.split()),
    }


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400
    text = data["text"].strip()
    if not text:
        return jsonify({"error": "Empty text"}), 400
    if len(text) > 2000:
        return jsonify({"error": "Text too long (max 2000 chars)"}), 400
    return jsonify(predict(text))


@app.route("/batch", methods=["POST"])
def batch_route():
    data = request.get_json()
    if not data or "texts" not in data:
        return jsonify({"error": "No texts provided"}), 400
    results = [predict(t) for t in data["texts"][:20]]
    return jsonify({"results": results, "count": len(results)})


@app.route("/stats", methods=["GET"])
def stats_route():
    return jsonify({
        "model": "Ensemble (LR + RF + GradBoost)",
        "vectorizer": "TF-IDF (1-2 ngrams, 5000 features)",
        "training_samples": len(TRAINING_DATA),
        "classes": ["Safe", "Cyberbullying"],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5050)
