# Tema 5.1 • Traducere engleză–franceză
Deschide Transformer.ipynb în Google Colab. Selectează un runtime CPU și rulează toate celulele în ordine. Datele sunt incluse. Pentru demonstrație modifică ultima celulă de cod, de exemplu demo("I like my job."). Nu este necesar să reantrenezi pentru fiecare exemplu. Graficele și scorurile sunt deja vizibile la deschidere.

Alternative locale cu Python 3.12 într-un mediu virtual curat
    python -m pip install -r requirements.txt
    python demo.py "I like my job."
    python experiment.py

demo.py folosește model4.pt inclus. experiment.py descarcă arhiva ManyThings dacă lipsește, apoi antrenează din nou și suprascrie rezultatele locale. Pentru comparația exactă folosește notebookul cu rebuild=False. Arhiva originală fra.zip are SHA-256 9e35994767f7307dc1fa9d5efcc36681f3756a1bdaaa02c1381b3eb11461261e. Datele online și implementările numerice pot evolua.

Fișiere TSV fără antet, UTF-8
- date.tsv conține ID de la zero, sursă, referință, atribuire. Primele 2359 sunt de antrenare, apoi 300 validare și 300 test.
- test.tsv conține sursa, referința, predicția cu 1 cap, predicția cu 4 capete.
- istoric.tsv conține numărul de capete, epoca și pierderea de validare.
- model1.pt și model4.pt includ starea și vocabularele din epoca 13.
- curbe.png și atentie.png arată validarea și media atenției încrucișate.

Date normalizate și filtrate din https://www.manythings.org/anki/ (Tatoeba, CC BY 2.0 FR, https://creativecommons.org/licenses/by/2.0/fr/). Vezi autorii pe fiecare rând din date.tsv. Păstrează atribuirea la redistribuire.
