import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load your labeled data
df = pd.read_csv('./data/goldset.csv')

# Prepare data
X = df['comment_text']
y = df['label']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Sexual in train: {(y_train == 'sexual').sum()}")
print(f"Not sexual in train: {(y_train == 'not_sexual').sum()}")

# Convert text to numerical features using TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,  # top 5000 most important words
    ngram_range=(1, 2),  # single words and word pairs
    min_df=2  # word must appear at least twice
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"\nFeature matrix shape: {X_train_vec.shape}")

# Train logistic regression model with balanced class weights
print("\nTraining model...")
model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# Evaluate
print("\n=== Model Performance ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("\n", classification_report(y_test, y_pred))

# Show confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test on some examples
print("\n=== Testing on new examples ===")
test_comments = [
    "Great analysis of the political situation",
    "Damn you're so hot, love those tits",
    "The economic policy is completely stupid",
    "Nice ass, show us more",
    "This article makes some good points about healthcare"
]

test_vec = vectorizer.transform(test_comments)
predictions = model.predict(test_vec)

for comment, pred in zip(test_comments, predictions):
    print(f"\nComment: {comment}")
    print(f"Prediction: {pred}")