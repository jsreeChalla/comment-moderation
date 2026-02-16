import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# Load model and tokenizer
# -----------------------------
print("Loading cardiffnlp/twitter-roberta-base-hate model...")
model_name = "cardiffnlp/twitter-roberta-base-hate"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# -----------------------------
# Load goldset data
# -----------------------------
print("Loading goldset.csv...")
df = pd.read_csv('./data/goldset.csv')

print(f"Total comments: {len(df)} | Sexual: {(df['label']=='sexual').sum()} | Not sexual: {(df['label']=='not_sexual').sum()}")

# -----------------------------
# Classify each comment
# -----------------------------
predictions = []
print("\nClassifying comments...")

for idx, comment in enumerate(df['comment_text']):
    if idx % 10 == 0:
        print(f"  Processed {idx}/{len(df)}")

    inputs = tokenizer(comment, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Convert logits to probabilities
    probs = torch.softmax(outputs.logits[0], dim=-1)

    # Model labels (cardiffnlp/twitter-roberta-base-hate):
    # 0: hate, 1: offensive, 2: neither
    hate_prob = probs[0].item()
    offensive_prob = probs[1].item()

    # Binary sexual approximation: anything offensive or hate above threshold
    prediction = 'sexual' if max(hate_prob, offensive_prob) > 0.5 else 'not_sexual'
    predictions.append(prediction)

print(f"  Processed {len(df)}/{len(df)}")

# -----------------------------
# Post-processing: tier logic
# -----------------------------
def apply_tiers(comment, pred):
    # Simple keyword-based tiers for sexual/explicit content
    sexual_keywords = ['tits','ass','pussy','boobs','nipples','sex','fuck','cock','dick','slut']
    comment_lower = comment.lower()
    
    if pred == 'sexual':
        return 'sexual'  # already flagged
    elif any(k in comment_lower for k in sexual_keywords):
        # Tier based on severity/number of keywords
        count = sum(comment_lower.count(k) for k in sexual_keywords)
        if count >= 3:
            return 'sexual_tier3'
        elif count == 2:
            return 'sexual_tier2'
        else:
            return 'sexual_tier1'
    else:
        return pred

tiered_preds = [apply_tiers(c, p) for c, p in zip(df['comment_text'], predictions)]
df['prediction'] = predictions
df['tiered_pred'] = tiered_preds
df['correct'] = df['label'] == df['tiered_pred']

# -----------------------------
# Evaluate
# -----------------------------
print("\n=== Model Performance (Binary) ===")
print(f"Accuracy: {accuracy_score(df['label'], df['prediction']):.3f}")
print("\n", classification_report(df['label'], df['prediction']))
print("\nConfusion Matrix:\n", confusion_matrix(df['label'], df['prediction']))

print("\n=== Post-Processed Tier Summary ===")
print(df['tiered_pred'].value_counts())

# Show comments changed by tiered post-processing
changed = df[df['prediction'] != df['tiered_pred']]
print("\n--- Comments Changed by Tiered Post-Processing ---")
for idx, row in changed.iterrows():
    print(f"Original Pred: {row['prediction']} | Tiered Pred: {row['tiered_pred']} | Comment: {row['comment_text'][:100]}")
