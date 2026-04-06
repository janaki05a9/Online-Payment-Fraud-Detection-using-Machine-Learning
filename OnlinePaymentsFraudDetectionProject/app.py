from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import numpy as np
import json
import os

app = Flask(__name__)
app.secret_key = 'supersecretkey'  

# Load trained model and scaler
model = joblib.load('fraud_model.pkl')
scaler = joblib.load('scaler.pkl')

# Users file
USERS_FILE = 'users.json'

# Helper functions to load/save users
def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f)

# --- Welcome Page ---
@app.route('/')
def welcome():
    return render_template('welcome.html')

# --- Index Page (Dashboard after login) ---
@app.route('/index')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', username=session['username'])

# --- Home / Prediction Form ---
@app.route('/home')
def home():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('home.html', username=session['username'])

# --- Prediction Route ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))
    try:
        step = float(request.form['step'])
        ptype = float(request.form['type'])
        amount = float(request.form['amount'])
        oldbalanceOrg = float(request.form['oldbalanceOrg'])
        newbalanceOrig = float(request.form['newbalanceOrig'])
        oldbalanceDest = float(request.form['oldbalanceDest'])
        newbalanceDest = float(request.form['newbalanceDest'])

        data = np.array([[step, ptype, amount, oldbalanceOrg, newbalanceOrig,
                          oldbalanceDest, newbalanceDest]])
        data = scaler.transform(data)
        prediction = model.predict(data)[0]

        # --- Updated: define result_text ---
        result_text = "is a Fraud" if prediction == 1 else "is not a fraud"

        return render_template('predict.html', prediction=result_text, username=session['username'])
    except Exception as e:
        return render_template('predict.html', prediction=f"Error: {str(e)}", username=session['username'])

# --- Login ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    users = load_users()
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        # Check if user is registered
        if username in users and users[username] == password:
            session['username'] = username
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error="Invalid credentials or user not registered!")

    return render_template('login.html')

# --- Register ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    users = load_users()
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if not username or not password:
            return render_template('register.html', error="All fields are required!")
        if password != confirm_password:
            return render_template('register.html', error="Passwords do not match!")
        if username in users:
            return render_template('register.html', error="Username already exists!")

        # Save user
        users[username] = password
        save_users(users)
        return redirect(url_for('login'))

    return render_template('register.html')

# --- Contact Page ---
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if 'username' not in session:
        return redirect(url_for('login'))

    message_sent = None
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        message = request.form['message']

        if name and email and message:
            message_sent = "✅ Thank you! Your message has been received."
        else:
            message_sent = "⚠️ Please fill in all fields."

    return render_template('contact.html', username=session['username'], message_sent=message_sent)

# --- Logout ---
@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)