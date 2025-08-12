from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained objects
with open("pca_model.pkl", "rb") as f:
    pca = pickle.load(f)

with open("label_encoders.pkl", "rb") as f:
    le_dict = pickle.load(f)

# Safe transform function to handle unseen labels
def safe_transform(le, value):
    if value in le.classes_:
        return le.transform([value])[0]
    else:
        return le.transform([le.classes_[0]])[0]  # fallback to first known label

@app.route("/", methods=["GET", "POST"])
def index():
    pca_result = None
    if request.method == "POST":
        day = request.form["day"]
        weather = request.form["weather"]
        road = request.form["road"]
        light = request.form["light"]

        # Encode safely
        day_val = safe_transform(le_dict["Day of Week"], day)
        weather_val = safe_transform(le_dict["Weather Conditions"], weather)
        road_val = safe_transform(le_dict["Road Condition"], road)
        light_val = safe_transform(le_dict["Lighting Conditions"], light)

        # Prepare input for PCA
        X_input = np.array([[day_val, weather_val, road_val, light_val]])
        X_pca = pca.transform(X_input)[0]

        # Interpret PCA result as categories
        if X_pca[0] > 0 and X_pca[1] > 0:
            meaning = "High-risk accident conditions"
        elif X_pca[0] < 0 and X_pca[1] > 0:
            meaning = "Moderate-risk accident conditions"
        elif X_pca[0] > 0 and X_pca[1] < 0:
            meaning = "Low-risk accident conditions"
        else:
            meaning = "Minimal-risk accident conditions"

        pca_result = meaning

    return render_template("index.html", pca_result=pca_result)

if __name__ == "__main__":
    app.run(debug=True)
