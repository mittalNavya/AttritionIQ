# AttritionIQ

### Employee Attrition Prediction & Workforce Analytics

**Turn employee data into actionable workforce insights.**

AttritionIQ is an interactive machine-learning application that explores
employee attrition patterns, estimates the likelihood of employee
turnover, and presents model performance through an accessible analytics
dashboard. Built with Python and Streamlit, the project brings together
data preparation, imbalanced-learning techniques, predictive modelling,
and visual interpretation in one application.

> **Project purpose:** Demonstrate how HR analytics and machine learning
> can support earlier identification of employee attrition risk.
> Predictions are analytical estimates---not certainty about an
> individual employee or a substitute for human judgement.

------------------------------------------------------------------------

## Explore the application

AttritionIQ includes five navigation pages:

  -----------------------------------------------------------------------
  Area                                What it offers
  ----------------------------------- -----------------------------------
  **Overview**                        A high-level view of the workforce
                                      dataset and attrition patterns

  **Predict Attrition**               An interactive form to estimate an
                                      employee's attrition probability
                                      from selected profile and
                                      job-related attributes

  **Workforce Insights**              Visual exploration of workforce
                                      characteristics and their
                                      relationship with attrition

  **Model Performance**               Evaluation metrics and visual
                                      diagnostics, including a confusion
                                      matrix and ROC curve

  **README**                          Project documentation displayed
                                      directly within the application
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Why this project matters

Employee turnover can create recruitment costs, disrupt teams, and
result in the loss of organisational knowledge. A structured attrition
analysis can help surface patterns that deserve further investigation.

AttritionIQ demonstrates a practical machine-learning workflow:

1.  Explore and understand employee data.
2.  Prepare numerical and categorical features for modelling.
3.  Address class imbalance during model training.
4.  Train a classification model.
5.  Evaluate predictions using more than accuracy alone.
6.  Present insights in an interactive application.

------------------------------------------------------------------------

## Dataset

This project uses the **IBM HR Analytics Employee Attrition &
Performance** sample dataset.

  Detail              Description
  ------------------- -----------------------------------------
  Dataset file        `WA_Fn-UseC_-HR-Employee-Attrition.csv`
  Records             1,470 employee records
  Original columns    35
  Prediction target   `Attrition` (`Yes` / `No`)
  Problem type        Binary classification

The dataset contains employee and job-related attributes such as age,
department, job role, job satisfaction, overtime, years at the company,
and other workforce characteristics.

**Data note:** This is a sample dataset for learning and demonstration.
It should not be treated as a representative sample of every
organisation or workforce.

------------------------------------------------------------------------

## Machine-learning approach

The project uses a Logistic Regression classifier as a clear,
interpretable baseline for binary classification.

The modelling workflow includes:

-   **Feature preparation:** Separate the target from the input
    features, process numerical and categorical variables, and exclude
    constant or identifier-style columns that do not provide useful
    predictive information.
-   **Train/test split:** Use a stratified 80/20 split so the
    target-class proportions are represented in both partitions.
-   **Class-imbalance handling:** Apply Synthetic Minority Over-sampling
    Technique (SMOTE) to the training data only. The test data remains
    untouched for evaluation.
-   **Model training:** Fit Logistic Regression to the prepared training
    data.
-   **Evaluation:** Review accuracy, precision, recall, F1-score,
    ROC-AUC, the confusion matrix, and the ROC curve.
-   **Interpretability:** Examine model coefficients to understand which
    encoded features are associated with higher or lower predicted
    attrition.

Preprocessing and resampling are kept within the modelling workflow so
that information from the test set is not used to prepare the training
data.

### Why use more than accuracy?

The dataset has fewer employees in the attrition class than in the
non-attrition class. A model could achieve a seemingly strong accuracy
score while missing many employees who leave. Precision, recall,
F1-score, ROC-AUC, and the confusion matrix provide a more complete view
of model behaviour.

------------------------------------------------------------------------

## Technology stack

-   **Python** --- application and machine-learning logic
-   **Streamlit** --- interactive web application
-   **Pandas / NumPy** --- data handling
-   **Scikit-learn** --- preprocessing, Logistic Regression, and
    evaluation
-   **imbalanced-learn** --- SMOTE for class-imbalance handling
-   **Plotly** --- interactive charts and visualisations

------------------------------------------------------------------------

## Run locally

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR-USERNAME/AttritionIQ.git
cd AttritionIQ
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Launch the application

``` bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your
browser to use AttritionIQ.

------------------------------------------------------------------------

## Project structure

``` text
AttritionIQ/
│
├── app.py
├── README.md
├── requirements.txt
├── render.yaml
├── .gitignore
├── original_home.py
│
└── data/
    └── WA_Fn-UseC_-HR-Employee-Attrition.csv
```

-   `app.py` --- Streamlit application and machine-learning workflow.
-   `data/` --- Employee attrition dataset.
-   `requirements.txt` --- Python dependencies.
-   `render.yaml` --- Render deployment configuration.
-   `.gitignore` --- Files and folders excluded from Git.
-   `original_home.py` --- Original project implementation.
-   `README.md` --- Project documentation.

------------------------------------------------------------------------

## Deployment

The project includes a `render.yaml` configuration for deployment on
Render.

Typical deployment steps:

1.  Push the project to a GitHub repository.
2.  Sign in to Render and create a new **Blueprint** deployment.
3.  Connect the GitHub repository.
4.  Review the settings detected from `render.yaml`.
5.  Deploy and wait for the build to finish.
6.  Open the public URL provided by Render.

Add the live application URL here once deployment is complete:

**Live demo:** `Add your Render URL here`

------------------------------------------------------------------------

## Understanding the results responsibly

AttritionIQ is an educational analytics project, not a production
employee-management or decision-making system.

-   A predicted probability is a model estimate, not a guarantee that an
    employee will leave.
-   Model performance depends on the dataset, feature quality,
    preprocessing, and evaluation setup.
-   Relationships learned from historical data do not establish cause
    and effect.
-   The sample dataset may not reflect the policies, culture, or
    workforce composition of a real organisation.
-   Predictions should never be used as the sole basis for employment
    decisions. Any real-world use would require careful validation,
    privacy safeguards, bias assessment, and appropriate human
    oversight.

------------------------------------------------------------------------

## Current scope and possible extensions

Potential next steps include:

-   Compare Logistic Regression with tree-based classification models.
-   Add cross-validation and systematic hyperparameter tuning.
-   Tune the classification threshold based on the intended
    precision/recall trade-off.
-   Add model calibration and subgroup performance checks.
-   Expand the dashboard with time-based or department-level analysis
    where suitable data is available.
-   Add automated tests and model/data validation checks.

------------------------------------------------------------------------

## Acknowledgements

-   **IBM HR Analytics Employee Attrition & Performance** sample
    dataset.
-   The open-source Python, Streamlit, scikit-learn, imbalanced-learn,
    Pandas, NumPy, and Plotly communities.

------------------------------------------------------------------------

## Author

**Your Name**\
GitHub: `Add your GitHub profile URL`

If you find this project useful, consider giving the repository a ⭐ on
GitHub.

------------------------------------------------------------------------

*AttritionIQ --- Understand workforce patterns. Explore attrition risk.
Make data-informed decisions.*
