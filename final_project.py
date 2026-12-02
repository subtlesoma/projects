import nltk
nltk.download("gutenberg")
from nltk.corpus import gutenberg
nltk.download("universal_tagset")

tokens = gutenberg.words("austen-emma.txt")
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))
clean_tokens = [token.lower() for token in tokens if token.lower() not in stop_words and token.isalnum()]

from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')

from nltk import pos_tag # импортируем пос-теггер, так как нам надо учесть, что при лемматизации через WordNet по умолчанию pos-tag == noun
nltk.download('averaged_perceptron_tagger_eng') # предварительно обученная модель, предназначенная для POS-теггинга
wnl = WordNetLemmatizer()
def universal_lemmatizer(clean_tokens):
  result = []
  for word, tag in pos_tag(clean_tokens, tagset='universal'):
    if tag == "VERB":
      pos = 'v'
    elif tag == "ADJ":
      pos = 'a'
    elif tag == "ADV":
      pos = 'r'
    else:
      pos = 'n'
    result.append(wnl.lemmatize(word, pos))

  return result
tokens_lemmatized = universal_lemmatizer(clean_tokens)

from nltk import FreqDist
fd = FreqDist(tokens_lemmatized)

print('20 самых частых лемм с частотами:')
for k, v in fd.most_common(20):
  print(f'Лемма: {k:<12} Частота: {v}')

print('Лексическое разнообразие текста:')
print(len(set(tokens_lemmatized)) / len(tokens_lemmatized))



from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures
finder = BigramCollocationFinder.from_words(tokens_lemmatized)
finder.apply_freq_filter(5) # отрбосили биграммы с частотой меньше 5

measures = BigramAssocMeasures()
top_10 = finder.score_ngrams(measures.pmi)[:10]

for bigram, score in top_10:
  print(f"{str(bigram):<23} - PMI score = {score}")