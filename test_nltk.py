import nltk, traceback, sys
try:
    result = nltk.word_tokenize('hello world')
    print('Success:', result)
except Exception as e:
    print('Error:', type(e).__name__, str(e))
    traceback.print_exc()
