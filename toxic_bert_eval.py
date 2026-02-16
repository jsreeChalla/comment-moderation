import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# --- Load model ---
print("Loading unitary/toxic-bert model...")
model_name = "unitary/toxic-bert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# --- Load goldset ---
print("Loading goldset.csv...")
df = pd.read_csv('./data/goldset.csv')
print(f"Total comments: {len(df)} | Sexual: {(df['label'] == 'sexual').sum()} | Not sexual: {(df['label'] == 'not_sexual').sum()}")

# --- Predict with model ---
predictions = []
max_probs_list = []

for idx, comment in enumerate(df['comment_text']):
    if idx % 10 == 0:
        print(f"  Processed {idx}/{len(df)}")
    
    inputs = tokenizer(comment, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits[0]
    probs = torch.softmax(logits, dim=-1)
    max_prob = probs.max().item()
    max_probs_list.append(max_prob)
    
    prediction = 'sexual' if max_prob > 0.75 else 'not_sexual'
    predictions.append(prediction)

df['model_pred'] = predictions
df['max_prob'] = max_probs_list

# --- Post-processing tiers ---
# Tiered post-processing based on keywords
keywords_tier1 = ['pussy', 'dick', 'ass', 'tits', 'nipples', 'boobs']
keywords_tier2 = ['hot', 'yummy', 'sexy', 'smokin', 'gorgeous']
keywords_tier3 = ['amazing body', 'show us more', 'fantastic tits']

tiered_preds = []

for idx, row in df.iterrows():
    pred = row['model_pred']
    comment_lower = row['comment_text'].lower()
    
    tier_flag = pred  # default
    if pred == 'not_sexual':
        # Tier1 keywords -> strongest flag
        if any(k in comment_lower for k in keywords_tier1):
            tier_flag = 'sexual_tier1'
        # Tier2 keywords -> moderate flag
        elif any(k in comment_lower for k in keywords_tier2):
            tier_flag = 'sexual_tier2'
        # Tier3 keywords -> weakest flag
        elif any(k in comment_lower for k in keywords_tier3):
            tier_flag = 'sexual_tier3'
    
    tiered_preds.append(tier_flag)

df['tiered_pred'] = tiered_preds

# --- Binary evaluation (use only model_pred, not tiered_pred) ---
y_true = df['label'].values
y_pred = df['model_pred'].values

print("\n=== Model Performance (Binary, before post-processing) ===")
print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
print("\n", classification_report(y_true, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

# --- Tiered post-processing summary ---
print("\n=== Post-Processed Tier Summary ===")
print(df['tiered_pred'].value_counts())

# Optional: Show which comments changed due to tiering
changed_comments = df[df['model_pred'] != df['tiered_pred']]
print("\n--- Comments Changed by Tiered Post-Processing ---")
for idx, row in changed_comments.iterrows():
    print(f"\nOriginal Pred: {row['model_pred']} | Tiered Pred: {row['tiered_pred']} | Comment: {row['comment_text'][:120]}")
