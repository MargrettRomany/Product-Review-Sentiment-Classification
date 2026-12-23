# Product Review Classifier
Machine Learning course project, Helwan National University. The project classifies clothing reviews as **Negative**, **Neutral** or **Positive**.

**Dataset:** Women's E-Commerce Clothing Reviews (23,486 reviews). Ratings 1–2 = Negative, 3 = Neutral, 4–5 = Positive.

## Folders
| Folder | Member | Work |
|---|---|---|
| `1_Rogina_EDA_LogisticRegression` | Rogina | EDA, Logistic Regression |
| `2_Mariam_Cleaning_NaiveBayes` | Mariam | Data cleaning, split, balancing, Naive Bayes |
| `3_Karen_Preprocessing_KNN` | Karen | Text preprocessing, TF-IDF, KNN |
| `4_Magy_DecisionTree` | Magy | Decision Tree |
| `5_Emy_RandomForest` | Emy | Random Forest, GridSearchCV |
| `6_George_SVM_GUI` | George | SVM, final comparison, GUI |
| `7_Team_Bonus_LightGBM` | Team | Bonus model |

Shared files: `data/`, `text_utils.py` (text cleaning), `ml_utils.py` (pipeline, training and evaluation) and `Product_Review_Classifier.ipynb` (the whole project in one notebook).

## How to run
```
pip install -r requirements.txt
cd 6_George_SVM_GUI
streamlit run app.py
```

## Results (test set, macro averages)
| Model | CV F1 | F1 | Accuracy | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.619 | 0.592 | 0.776 | 0.882 |
| LightGBM (bonus) | 0.602 | 0.606 | 0.792 | 0.881 |
| Naive Bayes | 0.601 | 0.601 | 0.764 | 0.884 |
| Random Forest | 0.598 | 0.588 | 0.789 | 0.874 |
| KNN | 0.517 | 0.515 | 0.632 | 0.860 |
| Decision Tree | 0.463 | 0.463 | 0.659 | 0.667 |

SVM and the final model choice will be added.
