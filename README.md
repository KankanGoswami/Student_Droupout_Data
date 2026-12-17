Student Dropout Prediction — Machine Learning Classification

An end-to-end supervised machine learning project that predicts whether a student is at risk of dropping out (dropout: 0 or 1). This repository covers exploratory data analysis (EDA), data leakage prevention, preprocessing pipelines, class imbalance handling, and model evaluation across multiple classifiers.

📌 Problem Statement & Business Impact

* Objective: Build a binary classification model to identify students likely to drop out early so academic institutions can provide timely intervention.
* Target Variable: dropout (1 = Dropout, 0 = Retained)
* Dataset Size: ~12,000 student records (student_dropout.csv)

🛠️ Tech Stack & Libraries

* Data Manipulation & Analysis: pandas, numpy
* Data Visualization: matplotlib, seaborn
* Preprocessing & Pipelines: scikit-learn (ColumnTransformer, OneHotEncoder, RobustScaler, train_test_split)
* Models Evaluated: LogisticRegression, DecisionTreeClassifier, RandomForestClassifier

🧠 Key ML Concepts & Interview Revision Notes


1. Data Leakage Prevention

* What was done: Dropped final_gpa before training.
* Why it matters (Interview Q&A): Data leakage happens when information from outside the training dataset—or data that would not be available at prediction time—is used to create the model. Including final_gpa artificially inflates training accuracy because final grades are only known after a student completes or leaves the term, making the model useless for early prediction.

2. Preprocessing & Feature Engineering

* Train-Test Split First: Splitting data into training and testing sets before fitting scalers or encoders prevents test set statistics from leaking into the training pipeline.
* ColumnTransformer: Applies different transformations to numerical and categorical columns cleanly in a single pipeline without manual concatenation errors.
* RobustScaler: Scales numerical features using the median and interquartile range (IQR) instead of the mean and standard deviation, making it resilient to outliers in student metrics.
* OneHotEncoder: Converts nominal categorical features into binary indicator columns without introducing false ordinal rankings.

3. Handling Class Imbalance

* The Challenge: In dropout datasets, retained students (0) typically outnumber dropouts (1), causing standard models to favor the majority class.
* Techniques Explored:
	• Oversampling: Increases minority class representation in the training set so the model learns dropout patterns effectively.
	• Undersampling: Reduces majority class samples to balance class distribution (trades off some training data volume for faster training and balanced recall).

4. Model Comparison & Trade-offs


Model	Strengths	Limitations	Key Interview Talking Point
Logistic Regression
	Fast, interpretable baseline; outputs calibrated probabilities	Assumes linear decision boundaries	Great baseline to benchmark complex tree models against
Decision Tree
	Captures non-linear rules; easy to visualize	High variance; prone to overfitting if unpruned	Controlled via hyperparameters like max_depth and min_samples_split
Random Forest
	Reduces variance via bagging and random feature subsets; strong out-of-the-box accuracy	Less interpretable than a single tree; slower inference	Combines multiple decorrelated trees to generalize better than a single Decision Tree


5. Evaluation Metrics (Why Accuracy Isn't Enough)

* Accuracy: Misleading on imbalanced datasets (a model predicting "no dropout" for everyone can still score high accuracy while missing every at-risk student).
* Precision: Out of all students flagged as at-risk, how many actually dropped out? (Important when intervention resources are limited).
* Recall (Sensitivity): Out of all students who actually dropped out, how many did the model catch? (Critical in dropout prediction because missing an at-risk student—a False Negative—is costly).
* F1-Score & ROC-AUC: Balances Precision and Recall into a single metric and measures class separation across thresholds.

📂 Repository Structure

text
Student_Droupout_Data/
├── src0.1.ipynb      # Complete EDA, preprocessing pipeline, model training & evaluation
└── README.md         # Project documentation & ML interview revision guide
Use code with caution.
