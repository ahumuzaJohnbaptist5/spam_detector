from django.shortcuts import render

# Create your views here.
from django.shortcuts import render
import pickle
import os

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load the model and vectorizer
model_path = os.path.join(BASE_DIR, 'detector', 'spam_model.pkl')
vectorizer_path = os.path.join(BASE_DIR, 'detector', 'vectorizer.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(vectorizer_path, 'rb') as f:
    vectorizer = pickle.load(f)

def index(request):
    result = None
    user_input = ""

    if request.method == 'POST':
        # Get the message from the HTML form
        user_input = request.POST.get('message', '')
        
        if user_input:
            # Vectorize the input and predict
            vectorized_input = vectorizer.transform([user_input])
            prediction = model.predict(vectorized_input)[0]
            
            # The prediction will be 'spam' or 'not spam' based on your training data
            result = prediction.upper()

    return render(request, 'detector/index.html', {'result': result, 'user_input': user_input})