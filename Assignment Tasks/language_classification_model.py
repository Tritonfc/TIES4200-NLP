from datasets import load_dataset
from numpy import ndarray
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay

ds = load_dataset("timpal0l/scandisent")

df = ds['train'].to_pandas()
df = pd.DataFrame(df)

label_dicts = {
    
    'sv': "Swedish",
    'no': "Norweigan",
    'en': "English",
    'fi': "Finnish",
    'da': "Danish"
}




le = LabelEncoder()
X = df['text']
y = df['language']

# print(y.value_counts())

y = le.fit_transform(y)

vectorizer = TfidfVectorizer()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# n-gram feature extraction using scikit learn
X_train_encoded = vectorizer.fit_transform(X_train)

X_test_encoded = vectorizer.transform(X_test)


# n-gram feature extraction manually
def get_ngrams(n, tokens):
    ngrams = []
    tokens = (n-1)*['<START>']+tokens
    for i in range(n - 1, len(tokens)):
        context = tuple(tokens[i - p - 1] for p in reversed(range(n - 1)))
        target_word = tokens[i]
        ngrams.append((context, target_word))
    return ngrams



lr_model = LogisticRegression()

def train_model():
    lr_model.fit(X_train_encoded,y_train)

def predict_model()->ndarray:
    y_pred = lr_model.predict(X_test_encoded)
    y_pred_de = le.inverse_transform(y_pred)
    for i, (document, prediction) in enumerate(zip(X_test[:20], y_pred_de[:20])):
        print(f"Document {i}: Text: {document}--Prediction:{label_dicts[prediction]}")
    
    return y_pred
    
        
        

def show_confusion_matrix(y_pred:ndarray):
    cm = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=cm,  display_labels=le.classes_)
    
    display.plot()
    plt.show()
        

        
        
train_model()
preds = predict_model()

show_confusion_matrix(preds)
        
        
    









    
    
    






    
