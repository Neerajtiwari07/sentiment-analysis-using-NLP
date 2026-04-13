import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the dataset
data = pd.read_csv('sentiment.csv')
text = data['text']
labels = data['label']

print("Dataset loaded successfully.")
print(data)
 
Tokenizer = Tokenizer(num_words=100)
Tokenizer.fit_on_texts(text)
sequences = Tokenizer.texts_to_sequences(text)
print("\nSequences")
print(sequences)

x = pad_sequences(sequences, maxlen=100)
y = labels
print("\nPadded Data")
print(x)

model = Sequential()
model.add(Embedding(input_dim=1000, output_dim=64, input_length=10))
model.add(LSTM(64))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', 
              loss='binary_crossentropy',
              metrics=['accuracy']
)
model.fit(x, y, epochs=10,) 
test_text = [" very bad experience"]

test_seq = Tokenizer.texts_to_sequences(test_text)
test_pad = pad_sequences(test_seq, maxlen=10)
prediction = model.predict(test_pad)
print("\nPrediction Value:",prediction)

if prediction > 0.5:
    print("Positive Sentiment")
else:    
    print("Negative Sentiment")
