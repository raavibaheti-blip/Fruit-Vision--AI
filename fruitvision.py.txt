
# ============================================================
# 🍎 FRUITVISION AI
# Fruit Recognition, Nutrition and Seasonal Information
# Built with Scikit-learn, OpenCV and Streamlit
# ============================================================

import os
import cv2
import joblib
import numpy as np
import streamlit as st

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils import shuffle
from PIL import Image

# ============================================================
# 1. SETTINGS
# ============================================================

DATASET_DIR = "dataset"
MODEL_FILE = "fruitvision_model.pkl"

FRUITS = [
    "apple",
    "banana",
    "strawberry",
    "blueberry",
    "dragon_fruit",
    "orange",
    "mango",
    "guava"
]

IMAGE_SIZE = (128, 128)

# ============================================================
# 2. NUTRITION AND FRUIT INFORMATION
# Approximate values per 100 grams of raw fruit
# ============================================================

FRUIT_INFO = {

    "apple": {
        "emoji": "🍎",
        "calories": 52,
        "carbs": 13.8,
        "fiber": 2.4,
        "protein": 0.3,
        "fat": 0.2,
        "vitamin_c": 4.6,
        "vitamins": "Vitamin C and vitamin B6",
        "season": "August to February",
        "benefits": "Provides dietary fiber and antioxidants.",
        "description": "A crunchy, juicy fruit available in red, green and yellow varieties."
    },

    "banana": {
        "emoji": "🍌",
        "calories": 89,
        "carbs": 22.8,
        "fiber": 2.6,
        "protein": 1.1,
        "fat": 0.3,
        "vitamin_c": 8.7,
        "vitamins": "Vitamin B6 and Vitamin C",
        "season": "Available throughout the year",
        "benefits": "Provides potassium and carbohydrates for energy.",
        "description": "A sweet tropical fruit with soft and creamy flesh."
    },

    "strawberry": {
        "emoji": "🍓",
        "calories": 32,
        "carbs": 7.7,
        "fiber": 2.0,
        "protein": 0.7,
        "fat": 0.3,
        "vitamin_c": 58.8,
        "vitamins": "Vitamin C and folate",
        "season": "November to March",
        "benefits": "Contains vitamin C and antioxidant compounds.",
        "description": "A juicy red berry with tiny seeds on its surface."
    },

    "blueberry": {
        "emoji": "🫐",
        "calories": 57,
        "carbs": 14.5,
        "fiber": 2.4,
        "protein": 0.7,
        "fat": 0.3,
        "vitamin_c": 9.7,
        "vitamins": "Vitamin C and Vitamin K",
        "season": "Late spring to summer in major growing regions",
        "benefits": "Contains anthocyanins and other antioxidants.",
        "description": "A small, round, blue-purple berry."
    },

    "dragon_fruit": {
        "emoji": "🐉",
        "calories": 57,
        "carbs": 12.9,
        "fiber": 3.1,
        "protein": 1.2,
        "fat": 0.1,
        "vitamin_c": 4.3,
        "vitamins": "Vitamin C and some B vitamins",
        "season": "Generally summer to autumn",
        "benefits": "Provides dietary fiber and antioxidant compounds.",
        "description": "A tropical fruit with bright skin and small edible seeds."
    },

    "orange": {
        "emoji": "🍊",
        "calories": 47,
        "carbs": 11.8,
        "fiber": 2.4,
        "protein": 0.9,
        "fat": 0.1,
        "vitamin_c": 53.2,
        "vitamins": "Vitamin C and folate",
        "season": "November to March for many Indian varieties",
        "benefits": "Supports a balanced diet with vitamin C and fiber.",
        "description": "A juicy citrus fruit with a sweet and tangy taste."
    },

    "mango": {
        "emoji": "🥭",
        "calories": 60,
        "carbs": 15.0,
        "fiber": 1.6,
        "protein": 0.8,
        "fat": 0.4,
        "vitamin_c": 36.4,
        "vitamins": "Vitamin A and Vitamin C",
        "season": "March to July",
        "benefits": "Provides vitamins A and C and useful plant compounds.",
        "description": "A sweet tropical fruit with juicy golden flesh."
    },

    "guava": {
        "emoji": "🟢",
        "calories": 68,
        "carbs": 14.3,
        "fiber": 5.4,
        "protein": 2.6,
        "fat": 1.0,
        "vitamin_c": 228,
        "vitamins": "Vitamin C and Vitamin A",
        "season": "Mainly rainy and winter seasons in India",
        "benefits": "Rich in vitamin C and dietary fiber.",
        "description": "A tropical fruit with fragrant flesh and edible seeds."
    }
}

# ============================================================
# 3. IMAGE FEATURE EXTRACTION
# ============================================================

def extract_features(image):

    image = cv2.resize(image, IMAGE_SIZE)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# ============================================================
# 4. LOAD DATASET
# ============================================================

def load_dataset():

    features = []
    labels = []

    for fruit in FRUITS:

        folder = os.path.join(DATASET_DIR, fruit)

        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Missing fruit folder: {folder}"
            )

        files = os.listdir(folder)

        print(f"Loading {fruit}: {len(files)} files")

        for filename in files:

            path = os.path.join(folder, filename)

            image = cv2.imread(path)

            if image is None:
                continue

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            feature = extract_features(image)

            features.append(feature)
            labels.append(fruit)

    if not features:
        raise ValueError("No valid fruit photographs found!")

    return np.array(features), np.array(labels)


# ============================================================
# 5. TRAIN THE AI
# ============================================================

def train_ai():

    print("\n🍎 Loading fruit photographs...")

    X, y = load_dataset()

    X, y = shuffle(X, y, random_state=42)

    print("\nTraining FruitVision AI...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=3,
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nTraining completed!")
    print("Test accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_FILE)

    print("\nModel saved successfully!")

    return model, accuracy


# ============================================================
# 6. LOAD SAVED MODEL
# ============================================================

@st.cache_resource
def load_model():

    if os.path.exists(MODEL_FILE):
        return joblib.load(MODEL_FILE)

    return None


# ============================================================
# 7. PREDICT FRUIT
# ============================================================

def predict_fruit(model, image):

    image = np.array(image.convert("RGB"))

    features = extract_features(image)

    features = features.reshape(1, -1)

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    confidence = float(np.max(probabilities))

    return prediction, confidence, probabilities


# ============================================================
# 8. DISPLAY FRUIT INFORMATION
# ============================================================

def show_nutrition(fruit):

    info = FRUIT_INFO[fruit]

    st.divider()

    st.header(
        info["emoji"] + " " + fruit.replace("_", " ").title()
    )

    st.write(info["description"])

    st.subheader("🥗 Nutritional Values")

    st.caption("Approximate values per 100 grams of raw fruit.")

    c1, c2, c3 = st.columns(3)

    c1.metric("Calories", f'{info["calories"]} kcal')
    c2.metric("Carbs", f'{info["carbs"]} g')
    c3.metric("Fiber", f'{info["fiber"]} g')

    c4, c5, c6 = st.columns(3)

    c4.metric("Protein", f'{info["protein"]} g')
    c5.metric("Fat", f'{info["fat"]} g')
    c6.metric("Vitamin C", f'{info["vitamin_c"]} mg')

    st.write("**Other vitamins:**", info["vitamins"])

    st.divider()

    st.subheader("🌱 Best Season to Eat")

    st.success(info["season"])

    st.subheader("💚 Health Benefits")

    st.info(info["benefits"])

    st.caption(
        "Nutrition values are approximate. Seasons vary by "
        "region, variety and growing conditions."
    )


# ============================================================
# 9. STREAMLIT WEBSITE
# ============================================================

st.set_page_config(
    page_title="FruitVision AI",
    page_icon="🍎",
    layout="wide"
)

st.title("🍎 FruitVision AI")

st.subheader(
    "Smart Fruit Recognition and Nutrition System"
)

st.write(
    "Discover fruits using artificial intelligence!"
)

st.sidebar.title("🍓 FruitVision Menu")

page = st.sidebar.radio(
    "Choose a page",
    [
        "Fruit Identifier",
        "Nutrition Guide",
        "Train AI",
        "About"
    ]
)

# ============================================================
# 10. TRAINING PAGE
# ============================================================

if page == "Train AI":

    st.header("🧠 Train Your Fruit AI")

    st.write(
        "The AI will learn from photographs inside your dataset folders."
    )

    st.warning(
        "Training again will replace the previous saved model."
    )

    if st.button("START TRAINING", type="primary"):

        try:

            with st.spinner("Training your AI..."):

                X, y = load_dataset()

                X, y = shuffle(X, y, random_state=42)

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.25,
                    random_state=42,
                    stratify=y
                )

                model = make_pipeline(
                    StandardScaler(),
                    SVC(
                        kernel="rbf",
                        C=3,
                        probability=True,
                        class_weight="balanced",
                        random_state=42
                    )
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                joblib.dump(model, MODEL_FILE)

                load_model.clear()

            st.success("🎉 FruitVision AI trained successfully!")

            st.metric(
                "Test Set Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            st.write("Training images:", len(X_train))
            st.write("Testing images:", len(X_test))

            st.text(
                classification_report(y_test, predictions)
            )

        except Exception as error:

            st.error(f"Training error: {error}")


# ============================================================
# 11. FRUIT IDENTIFIER PAGE
# ============================================================

elif page == "Fruit Identifier":

    st.header("🔍 Identify a Fruit")

    model = load_model()

    if model is None:

        st.warning(
            "Please go to Train AI and train your model first."
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload a fruit photograph",
            type=["jpg", "jpeg", "png"]
        )

        camera_file = st.camera_input(
            "Or take a photograph"
        )

        selected_file = camera_file if camera_file else uploaded_file

        if selected_file is not None:

            image = Image.open(selected_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded fruit",
                use_container_width=True
            )

            if st.button("IDENTIFY MY FRUIT", type="primary"):

                fruit, confidence, probabilities = predict_fruit(
                    model,
                    image
                )

                st.subheader("AI Prediction")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                if confidence < 0.60:

                    st.warning(
                        "Low confidence. The prediction may be incorrect. "
                        "Try a clearer photograph."
                    )

                else:

                    st.success(
                        "Identified: "
                        + fruit.replace("_", " ").title()
                    )

                show_nutrition(fruit)

                st.subheader("All Prediction Scores")

                for name, score in zip(
                    model.classes_,
                    probabilities
                ):

                    st.write(
                        name.replace("_", " ").title()
                        + f": {score * 100:.2f}%"
                    )

                    st.progress(float(score))


# ============================================================
# 12. NUTRITION GUIDE
# ============================================================

elif page == "Nutrition Guide":

    st.header("🥗 Fruit Nutrition Guide")

    fruit = st.selectbox(
        "Choose a fruit",
        FRUITS,
        format_func=lambda x: x.replace("_", " ").title()
    )

    show_nutrition(fruit)


# ============================================================
# 13. ABOUT PAGE
# ============================================================

elif page == "About":

    st.header("About FruitVision AI")

    st.write("""
    FruitVision AI is a Python machine-learning project.

    It uses:
    - Scikit-learn
    - Support Vector Machine (SVM)
    - HOG image feature extraction
    - OpenCV
    - Streamlit
    - NumPy

    It identifies eight fruit categories and provides
    nutritional and seasonal information.

    This is an educational image classifier, not a
    medical or nutritional diagnostic tool.
    """)

    st.success("Made with Python ❤️")

# ============================================================
# END OF FRUITVISION AI
# ============================================================
