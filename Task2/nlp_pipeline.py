import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, FreqDist, ngrams
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('vader_lexicon')

def preprocess_text(text):
    """Lowercase, remove punctuation, tokenize, remove stopwords, lemmatize."""
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords.words('english') and t.isalpha()]
    lemmatizer = WordNetLemmatizer()
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return lemmas

def get_pos_tags(tokens):
    """Return POS-tagged tokens."""
    return pos_tag(tokens)

def get_sentiment_scores(sentences):
    """Return compound sentiment scores for sentences."""
    sia = SentimentIntensityAnalyzer()
    return [sia.polarity_scores(s)['compound'] for s in sentences]

def get_top_frequencies(tokens, n=20):
    """Return top n most common words."""
    return FreqDist(tokens).most_common(n)

def get_ngrams(tokens, n=2, top_n=15):
    """Return top n-grams."""
    ng = list(ngrams(tokens, n))
    return FreqDist(ng).most_common(top_n)
