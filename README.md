
# 🏥 HealthTrack AI
### AI-Powered Symptom Analysis Assistant

HealthTrack AI is a machine learning-based web application that analyzes user-entered symptoms and suggests the top three potential health conditions with associated model confidence scores.

The application is developed using Python, Scikit-learn and Streamlit. It uses a mock symptom dataset to demonstrate a basic text classification workflow.

> **Disclaimer:** This is an educational demonstration, not a medical diagnostic tool. Predictions are based on fictional mock data and must not be used for medical decisions.

---

## 📌 Project Overview

The goal of HealthTrack AI is to demonstrate how machine learning can be used to process text-based symptom inputs and classify them into potential health-condition categories.

Users can:
- Enter one or multiple symptoms.
- Receive three potential condition suggestions.
- View the model confidence scores.
- Download prediction results as a CSV file.
- Receive appropriate error messages for invalid or unsupported inputs.

---

## ✨ Features

- **Symptom Input Form:** Users can enter multiple symptoms.
- **Input Validation:** Prevents empty or whitespace-only submissions.
- **Machine Learning Predictions:** Predicts potential conditions using a trained classification model.
- **Top 3 Results:** Displays three potential conditions with confidence scores.
- **Results Visualization:** Displays confidence scores using Streamlit metrics and progress bars.
- **Save Results:** Allows users to download prediction results in CSV format.
- **Error Handling:** Handles cases where the model cannot generate predictions.
- **Automated Testing:** Includes Pytest test cases for core functionality.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Pandas | Dataset handling and CSV export |
| NumPy | Numerical processing |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification algorithm |
| Joblib | Model serialization |
| Pytest | Automated testing |

---

## 📂 Project Structure

```text
HealthTrack-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── symptoms_dataset.csv
│
├── model/
│   ├── __init__.py
│   ├── train_model.py
│   ├── prediction.py
│   └── healthtrack_model.joblib
│
├── utils/
│   ├── __init__.py
│   └── validation.py
│
└── tests/
    └── test_prediction.py
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/bhuvanakadiyam/HealthTrack-AI.git
```

### 2. Navigate to the Project Directory

```bash
cd HealthTrack-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🤖 Machine Learning Model

HealthTrack AI uses a text classification pipeline consisting of:

**1. Data Preprocessing**

- Loads the mock symptom dataset.
- Converts symptom text to lowercase.
- Removes unnecessary whitespace.
- Handles missing and empty records.

**2. Feature Extraction – TF-IDF**

Term Frequency–Inverse Document Frequency (TF-IDF) converts symptom text into numerical features that can be processed by a machine learning algorithm.

The model uses unigram and bigram features.

**3. Classification – Logistic Regression**

Logistic Regression is trained to classify symptom descriptions into corresponding condition categories.

**4. Model Evaluation**

The dataset is divided into:
- 80% training data.
- 20% testing data.

**5. Model Saving**

The final trained pipeline is saved using Joblib as:

```text
model/healthtrack_model.joblib
```

---

## 📊 Dataset Information

The project uses a fictional mock dataset containing:

- Total records: 75
- Unique condition categories: 15
- Examples per category: 5
- Dataset columns: `symptoms`, `condition`

The dataset is created exclusively for demonstrating machine learning concepts.

It is not collected from clinical records and is not medically validated.

---

## 📈 Model Evaluation

The current model training run produced the following result:

| Evaluation Metric | Result |
|---|---:|
| Training Records | 60 |
| Testing Records | 15 |
| Accuracy | 73.33% |

The evaluation dataset is very small, with only one test example per condition. Therefore, this accuracy is not a reliable measure of real-world performance.

The model confidence scores are classification scores, not calibrated medical probabilities.

---

## 🚀 Model Training

To train the machine learning model, run:

```bash
python model/train_model.py
```

This script:
1. Loads the mock dataset.
2. Preprocesses the data.
3. Splits the data into training and testing sets.
4. Extracts TF-IDF features.
5. Trains the Logistic Regression classifier.
6. Evaluates the model.
7. Saves the trained model using Joblib.

---

## ▶️ Running the Application

After installing the dependencies and ensuring the trained model exists, run:

```bash
python -m streamlit run app.py
```

Open your browser and visit:

```text
http://localhost:8501
```

---

## 🧪 Example Input and Output

### Example Input

```text
fever cough sore throat runny nose
```

### Example Output

```text
Top 3 Potential Conditions:

1. Common Cold - 24.01%
2. Respiratory Infection - 12.44%
3. Allergic Rhinitis - 7.36%
```

The displayed values are an example from a training run. Actual predictions and scores may vary depending on the input and trained model.

---

## ⚠️ Input Validation and Error Handling

The application handles the following scenarios:

| Scenario | Expected Application Response |
|---|---|
| Empty symptom input | Please enter at least one symptom |
| Whitespace-only input | Please enter at least one symptom |
| Valid known symptoms | Displays three potential conditions |
| Unknown symptom vocabulary | Unable to predict conditions at this time |
| Model prediction failure | Unable to predict conditions at this time |

---

## 💾 Saving Prediction Results

Users can download their prediction results as a CSV file.

The downloaded file contains:

- Input Symptoms
- Condition
- Confidence

The CSV export does not include a generated timestamp.

---

## 🧪 Automated Testing

The project uses Pytest to verify core functionality.

Run the tests using:

```bash
python -m pytest tests/test_prediction.py -v
```

### Test Cases

| Test Case | Description |
|---|---|
| Empty Symptoms | Checks empty input validation |
| Valid Symptoms | Checks valid input acceptance |
| Whitespace Symptoms | Checks whitespace-only input |
| Unknown Symptoms | Checks unsupported symptom vocabulary |
| Valid Prediction | Checks top three model predictions |

**Latest test execution:** 5 out of 5 tests passed.

---

## 🧠 Key Technical Decisions

**1. Streamlit**

Selected to create an interactive web application using Python without requiring a separate frontend framework.

**2. TF-IDF Vectorization**

Selected to convert symptom descriptions into numerical text features suitable for classification.

**3. Logistic Regression**

Selected as a simple and interpretable baseline classification algorithm for the small mock dataset.

**4. Top 3 Predictions**

The application displays the three highest-scoring model outputs instead of only one condition.

**5. Joblib**

Used to save and reload the complete trained machine learning pipeline.

**6. CSV Export**

Implemented a downloadable CSV option to allow users to save their prediction results.

**7. Pytest**

Used to verify input validation, unknown symptom handling and prediction functionality.

---

## 🤝 AI Usage Disclosure

**AI Tool Used:** ChatGPT by OpenAI.

AI assistance was used during development for:

- Project planning and breaking down assignment requirements.
- Understanding Python and machine learning concepts.
- Drafting code for model training and prediction.
- Developing symptom validation logic.
- Building the Streamlit application interface.
- Troubleshooting errors and improving code.
- Preparing automated tests.
- Creating and improving project documentation.

### What I Verified and Changed

During development, I:

- Executed the model training script and verified successful model generation.
- Checked the dataset loading and preprocessing process.
- Ran sample symptom predictions and checked the returned results.
- Tested empty, valid and unknown symptom inputs.
- Ran all five automated Pytest cases successfully.
- Launched the Streamlit application and tested its functionality.
- Verified the three prediction results and confidence score display.
- Tested CSV downloads and updated the export to remove the Generated At column.
- Reviewed the application against the assignment requirements.

ChatGPT was used as an assistance tool. The code was executed and tested as part of the project development process. I am responsible for understanding and explaining the implementation.

---

## 🔮 Future Improvements

- Expand the mock dataset with more diverse examples.
- Improve model performance using a larger, validated dataset.
- Evaluate the model using cross-validation and additional metrics.
- Add more robust symptom preprocessing.
- Improve model confidence calibration.
- Add secure user authentication and privacy-conscious result storage, if required.

---

## ⚕️ Medical Disclaimer

HealthTrack AI is an educational machine learning project.

It does not provide medical diagnoses, treatment recommendations or professional medical advice.

The dataset is fictional, and the model has not been clinically validated. The predictions and confidence scores must not be used to make healthcare decisions.

Always consult a qualified healthcare professional for medical concerns.

---

## 👩‍💻 Author

Developed as part of an AI/ML Engineer build-round assignment.

**Project:** HealthTrack AI  
**Category:** Machine Learning / Natural Language Processing  
**Application:** Python + Streamlit
```

## Before we move to GitHub

There are three important things to verify:

1. Your `requirements.txt` contains all six packages: Streamlit, Pandas, Scikit-learn, NumPy, Joblib and Pytest.
2. Your `.gitignore` excludes `venv/`, `__pycache__/`, `.pytest_cache/` and other unnecessary generated files.
3. Your `model/healthtrack_model.joblib` is included in the repository so the reviewer can run the application without training the model again.

<badge color="success">README prepared</badge>

**Next:** Save this README and tell me. I'll guide you through creating the `.gitignore` and publishing your project as a public GitHub repository, step by step.