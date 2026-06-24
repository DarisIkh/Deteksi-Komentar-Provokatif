import json

# Load the notebook
with open('Komen YT.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Define the bigram code cell content
bigram_code = """from sklearn.feature_extraction.text import CountVectorizer

vectorizer_bow = CountVectorizer(ngram_range=(2,2))

if 'text_stopword' in df_latih.columns:
    X_text_bigram = df_latih['text_stopword']
elif 'text_clean' in df_latih.columns:
    X_text_bigram = df_latih['text_clean']
else:
    X_text_bigram = df_latih['raw_text']

X_bow_bigram = vectorizer_bow.fit_transform(X_text_bigram.astype(str))

X_combined_text_bigram = df_augmented['text_stopword']
X_combined_bow_bigram = vectorizer_bow.transform(X_combined_text_bigram.astype(str))

df_provokatif_augmented = df_augmented[df_augmented['label_manual'] == 'Provokatif']

print("Training and augmented data re-vectorized with bigrams.")
print(f"Shape of X_bow_bigram: {X_bow_bigram.shape}")
print(f"Shape of X_combined_bow_bigram: {X_combined_bow_bigram.shape}")"""

# Create a new code cell
new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [bigram_code]
}

# Append the new cell to the notebook
notebook['cells'].append(new_cell)

# Save the notebook
with open('Komen YT.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print("Bigram code cell added to Komen YT.ipynb")
