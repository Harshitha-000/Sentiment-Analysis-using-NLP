import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
nltk.download('stopwords')
nltk.download('wordnet')
print("Current Working Directory:")
print(os.getcwd())
df = pd.read_excel("Twitter_Data.xlsx")
print("\nDataset Loaded Successfully!")
print(df.head())
print(df.info())
df = df.dropna()

df['clean_text'] = df['clean_text'].astype(str)

df['category'] = df['category'].astype(int)

df['sentiment'] = df['category'].map({
    -1: 'Negative',
     0: 'Neutral',
     1: 'Positive'
})


lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['processed_text'] = df['clean_text'].apply(preprocess)

print("\nText Preprocessing Done!")
print(df[['clean_text', 'processed_text']].head())


vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df['processed_text'])
y = df['category']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=['Negative', 'Neutral', 'Positive']
))



plt.figure(figsize=(7, 5))
sns.countplot(x='sentiment', data=df)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.show()



def predict_sentiment(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        return "Positive 😊"
    elif prediction == 0:
        return "Neutral 😐"
    else:
        return "Negative 😡"


print("\nCustom Predictions:")
print(predict_sentiment("I love this product, it is amazing"))
print(predict_sentiment("This is okay, nothing special"))
print(predict_sentiment("Worst experience ever, very disappointed"))
