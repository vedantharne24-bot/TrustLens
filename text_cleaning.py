"""The same cleaning for training and for predictions. The model only knows cleaned words."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))

ps = PorterStemmer()


def clean_text(text):
    words = re.sub('[^a-zA-Z]', ' ', str(text)).lower().split()
    return ' '.join(ps.stem(word) for word in words if word not in stop_words)
