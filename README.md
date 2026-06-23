# Customer Churn Prediction Pipeline

## 📌 Project Overview
This project implements a Machine Learning workflow to predict customer churn based on user behavior and engagement metrics. By analyzing customer patterns, the goal is to identify at-risk users proactively so businesses can implement targeted retention strategies.

## 🛠️ Tech Stack & Libraries
- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `scikit-learn`

## 📊 Dataset & Features
The model utilizes a generated dataset containing behavioral indicators for 1,000 customers:
- `Usage_Hours`: Total active hours logged by the user.
- `Subscription_Months`: The length of time the customer has been subscribed.
- `Customer_Support_Calls`: Number of interactions with customer service.
- `Churn` (Target Variable): Binary classification where `1` indicates the customer left, and `0` indicates they stayed.

## 🧠 Model Workflow
1. **Data Preprocessing:** Handled features splitting into inputs ($X$) and target labels ($y$).
2. **Train-Test Split:** Partitioned the data into an **80% training set** and a **20% testing set** (`random_state=42` for reproducibility).
3. **Model Selection:** Implemented a `RandomForestClassifier` to capture non-linear relationships and interactions between behavioral features.
4. **Evaluation:** Evaluated model performance using `accuracy_score` and a detailed `classification_report`.
