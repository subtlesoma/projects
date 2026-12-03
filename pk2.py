import nltk
nltk.download('brown')
nltk.download('universal_tagset') # загружаем стандартный список пос-тегов
from nltk.corpus import brown
from nltk import FreqDist

tokens = brown.tagged_words(categories="science_fiction", tagset="universal")
tags = [tag for word, tag in tokens] # извлекаем только пос-теги
fd = FreqDist(tags) # получаем частотный словарь пос-тегов - "пос-тег": "кол-во"

print(f'Всего слов: {len(tokens)}')
print(f'NOUN {round(fd["NOUN"] / len(tokens) * 100, 1)} %') 
print(f'VERB {round(fd["VERB"] / len(tokens) * 100, 1)} %')
print(f'ADJ {round(fd["ADJ"] / len(tokens) * 100, 1)} %')
print(f'ADV {round(fd["ADV"] / len(tokens) * 100, 1)} %')

# print(f'Всего слов: {len(tokens)}\n NOUN {round(fd["NOUN"] / len(tokens) * 100, 1)} %\n VERB {round(fd["VERB"] / len(tokens) * 100, 1)} %\n ADJ {round(fd["ADJ"] / len(tokens) * 100, 1)} %\n ADV {round(fd["ADV"] / len(tokens) * 100, 1)} %')