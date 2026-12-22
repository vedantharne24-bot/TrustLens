from flask import Flask, render_template, request, jsonify
import os
import pickle
import re
from bs4 import BeautifulSoup
from requests import RequestException

from safe_fetch import fetch
from text_cleaning import clean_text

app = Flask(__name__)

# Load the single Pipeline object
with open(os.path.join(app.root_path, "model.pkl"), "rb") as f:
    model = pickle.load(f)

def scrape_all_reviews(url):
    """Scrapes multiple reviews from common HTML structures."""
    try:
        soup = BeautifulSoup(fetch(url), 'html.parser')
        
        # Look for common review-related classes
        potential_tags = soup.find_all(['p', 'div', 'span'], 
            class_=re.compile(r'review-text|content|comment-body', re.I))
        
        # Extract unique texts longer than 40 chars
        reviews = list(set([r.get_text(strip=True) for r in potential_tags if len(r.get_text()) > 40]))
        return reviews if reviews else None
    except RequestException as e:
        print(f"Scraping Error: {e}")
        return None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        input_data = str(data.get('text', '')).strip()
        if not input_data:
            return jsonify({'error': 'Enter a review or a link first.'}), 400
        is_link = data.get('is_link', False)
        final_results = []

        if is_link:
            review_list = scrape_all_reviews(input_data)
            if not review_list:
                return jsonify({'error': 'Neural Link severed: No reviews found on this URL.'})
            texts_to_analyze = review_list[:8] # Limit for performance
        else:
            texts_to_analyze = [input_data]

        for text in texts_to_analyze:
            cleaned = clean_text(text)  # The model was trained on cleaned text
            prediction = model.predict([cleaned])[0]
            probs = model.predict_proba([cleaned])[0]
            final_results.append({
                'text': text[:140] + ("..." if len(text) > 140 else ""),
                'prediction': "Fake" if prediction == 1 else "Real",
                'confidence': round(max(probs) * 100, 2)
            })

        return jsonify({'results': final_results})
    except ValueError as e:  # A link we refuse to open
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=os.getenv('FLASK_DEBUG') == '1')