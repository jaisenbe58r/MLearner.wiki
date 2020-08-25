# FUNCIONES DE AYUDA AL PROCESADO DE TEXTO

# MLearner

**MLearner** pretende ser una librería de herramientas útiles para desarrollar algoritmos de Machine Learning e IA de manera más fácil e intuitiva. El desarrollo de esta librería me ha servido para adquirir conocimientos de creación de un proyecto de desarrollo software:

- Integración Continua y Despliegue Continuo.

- Gestión de Repositorio a nivel de proyecto.

- Gestión de Repositorio OpenSource.

- Clean Code en desarrollo software.

- Frameworks Machine Learning y Deep Learning.

- Automatización de testing.

- Documentación de código.

- Documentación de la Librería entorno Web.

- Empaquetación y publicación en Pypi.

![mlearner_web.png](images\mlearner_web.png)


### PyPI
Para instalar **MLearner** ejecute:
```python
pip install mlearner
```

Como alternativa, puede descargar el paquete directamente desde PyPI https://pypi.python.org/pypi/mlearner, posteriormente desarchivelo y navegue hasta la ruta del paquete, una vez allí ejecute el siguiente comando:
```python
python setup.py install
```


### Links
- **Documentation:** https://jaisenbe58r.github.io/MLearner/
- **Source code repository:** https://github.com/jaisenbe58r/MLearner
- **PyPI:** https://pypi.python.org/pypi/mlearner


***

# Text Helper Functions

Implementation of functions for Natural language Processing

> from mlearner.nlp.helpers import *

## Overview
#### Helpers


List of implemented modules:

- URL
- Emoticons
- Email
- Hash
- Mention
- Number
- Phone Number
- Year
- Non Alphanumeric
- Punctuations
- Repetitive Character
- Dollar
- Number-Greater
- Number-Lesser
- Dates
- Only Words
- Only Numbers
- Boundaries
- Search
- Pick Sentence
- Duplicate Sentence
- Caps Words
- Length of Words
- Length of Characters
- Get ID
- Specific String Rows
- Hex code to Color
- Tags
- IP Address
- Mac Address
- Subword
- Latitude & Longitude
- PAN
- Phone Number Country Code
- Domain

## Importación de Librerias


```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mlearner import nlp 
from mlearner.preprocessing import DataAnalyst
from mlearner.utils import keras_checkpoint

import emoji

%load_ext autoreload
%autoreload 2

%matplotlib inline
```

    The autoreload extension is already loaded. To reload it, use:
      %reload_ext autoreload
    

## Carga del dataset

**SMS Spam Collection v.1**

The SMS Spam Collection v.1 (hereafter the corpus) is a set of SMS tagged messages that have been collected for SMS Spam research. It contains one set of SMS messages in English of 5,574 messages, tagged acording being ham (legitimate) or spam.

The Grumbletext Web site is: http://www.grumbletext.co.uk/


```python
file = "data/SMSSpamCollection.txt"
file_csv = "data/SMSSpamCollection.csv"

if not os.path.isfile(file_csv):
    text = nlp.open_txt(file).replace("\t", "\n").split("\n")
    del text[-1] # Se borra la linea del final

    d = {'target': text[0::2], 'text': text[1::2]}
    sms = pd.DataFrame(d)
    sms.to_csv("data/SMSSpamCollection.csv", index=False)
else:
    sms = pd.read_csv(file_csv)

sms.head(5)
```


<div>
<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>text</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>Go until jurong point, crazy.. Available only ...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>Ok lar... Joking wif u oni...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>Free entry in 2 a wkly comp to win FA Cup fina...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>U dun say so early hor... U c already then say...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>Nah I don't think he goes to usf, he lives aro...</td>
    </tr>
  </tbody>
</table>
</div>




```python
dataset = DataAnalyst.load_dataframe(sms)
dataset.distribution_targets(target=["target"])
```


![png](images/output_12_0.png)

***

## Procesado del Texto


```python
data_clean = dataset.data.copy()
```

### URLs

* **find_url(text)**: Búsqueda de URLs en el texto


```python
from mlearner.nlp.helpers import find_url
```


```python
data_clean['url'] = dataset.data['text'].apply(lambda x : find_url(x))
data_clean[data_clean["url"]!=""][["target", "url"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>url</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>15</th>
      <td>spam</td>
      <td>http://wap.</td>
    </tr>
    <tr>
      <th>305</th>
      <td>spam</td>
      <td>http://img.</td>
    </tr>
    <tr>
      <th>518</th>
      <td>spam</td>
      <td>http://www.bubbletext.com</td>
    </tr>
    <tr>
      <th>635</th>
      <td>spam</td>
      <td>http://www.e-tlp.co.uk/expressoffer</td>
    </tr>
    <tr>
      <th>833</th>
      <td>spam</td>
      <td>http://www.e-tlp.co.uk/expressoffer</td>
    </tr>
  </tbody>
</table>
</div>



***

### Emojis


* **find_emoji(text)**: Búsqueda de emojis en el texto.

* **remove_emoji(text)**: Borra los _emoji_ del texto.


```python
from mlearner.nlp.helpers import find_emoji, remove_emoji
```


```python
sentence="I play ⚽ ... 😁"
find_emoji(sentence)
```




    ['soccer_ball', 'beaming_face_with_smiling_eyes']




```python
data_clean['emoji'] = dataset.data['text'].apply(lambda x : find_emoji(x))
data_clean['text'] = dataset.data['text'].apply(lambda x : remove_emoji(x))
```

***

### Email


* **find_email(text)**: Extracción de emails del texto.



```python
from mlearner.nlp.helpers import find_email
```


```python
data_clean['emails'] = dataset.data['text'].apply(lambda x : find_email(x))
data_clean[data_clean["emails"]!=""][["target", "emails"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>emails</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>135</th>
      <td>spam</td>
      <td>31p.msg@150p</td>
    </tr>
    <tr>
      <th>136</th>
      <td>ham</td>
      <td>yijue@hotmail.com</td>
    </tr>
    <tr>
      <th>235</th>
      <td>spam</td>
      <td>recd@thirtyeight</td>
    </tr>
    <tr>
      <th>474</th>
      <td>spam</td>
      <td>31p.msg@150p</td>
    </tr>
    <tr>
      <th>541</th>
      <td>spam</td>
      <td>MonthlySubscription@50p</td>
    </tr>
  </tbody>
</table>
</div>



***

### Hash

* **find_hash(text)**: Búsqueda de Hashtags en el texto



```python
from mlearner.nlp.helpers import find_hash
```


```python
data_clean['Hash'] = dataset.data['text'].apply(lambda x : find_hash(x))
data_clean[data_clean["Hash"]!=""][["target", "Hash"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>Hash</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>471</th>
      <td>spam</td>
      <td>5000</td>
    </tr>
    <tr>
      <th>1781</th>
      <td>spam</td>
      <td>150</td>
    </tr>
    <tr>
      <th>1985</th>
      <td>spam</td>
      <td>5000</td>
    </tr>
    <tr>
      <th>3895</th>
      <td>spam</td>
      <td>5000</td>
    </tr>
  </tbody>
</table>
</div>




```python
data_clean["text"].iloc[471]
```




    'okmail: Dear Dave this is your final notice to collect your 4* Tenerife Holiday or #5000 CASH award! Call 09061743806 from landline. TCs SAE Box326 CW25WX 150ppm'



***

### Mention

* **find_at(text)**: Búsqueda de menciones "@" en el texto



```python
from mlearner.nlp.helpers import find_at
```


```python
data_clean['Mention'] = dataset.data['text'].apply(lambda x : find_at(x))
data_clean[data_clean["Mention"]!=""][["target", "Mention"]].tail(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>Mention</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3299</th>
      <td>spam</td>
      <td>150p</td>
    </tr>
    <tr>
      <th>3501</th>
      <td>spam</td>
      <td>kiefer</td>
    </tr>
    <tr>
      <th>4906</th>
      <td>spam</td>
      <td>Warner kiosk kiosk</td>
    </tr>
    <tr>
      <th>5104</th>
      <td>spam</td>
      <td>netvision</td>
    </tr>
    <tr>
      <th>5344</th>
      <td>spam</td>
      <td>150p</td>
    </tr>
  </tbody>
</table>
</div>



***

### Numbers

* **find_number(text)**: Búsqueda de números en el texto.



```python
from mlearner.nlp.helpers import find_number
```


```python
data_clean['Numbers'] = dataset.data['text'].apply(lambda x : find_number(x))
data_clean[data_clean["Numbers"]!=""][["target", "Numbers"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>Numbers</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>2 21 2005 87121 08452810075 18</td>
    </tr>
    <tr>
      <th>5</th>
      <td>spam</td>
      <td>3 1 50</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ham</td>
      <td>9</td>
    </tr>
    <tr>
      <th>8</th>
      <td>spam</td>
      <td>900 09061701461 341 12</td>
    </tr>
    <tr>
      <th>9</th>
      <td>spam</td>
      <td>11 08002986030</td>
    </tr>
  </tbody>
</table>
</div>



***

### Phone Number

* **find_phone_number(text)**: Búsqueda de números de telefono españoles en el texto.



```python
from mlearner.nlp.helpers import find_phone_number
```


```python
data_clean['phone_number'] = dataset.data['text'].apply(lambda x : find_phone_number(x))
```


```python
find_phone_number("+34666999666")
```




    [('+34', '6', '6')]



***

### Find Year

* **find_year(text)**: Búsqueda de años de nacimiento en el texto [1940-2040]



```python
from mlearner.nlp.helpers import find_year
```


```python
data_clean['Years'] = dataset.data['text'].apply(lambda x : find_year(x))
data_clean[data_clean["Years"]!=""][["target", "Years"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>Years</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>[2005]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>[]</td>
    </tr>
  </tbody>
</table>
</div>



***

### Non Alphanumeric characters

* **find_nonalp(text)**: Extracción de caracteres no alfanuméricos.



```python
from mlearner.nlp.helpers import find_nonalp
```


```python
data_clean['nonalp'] = dataset.data['text'].apply(lambda x : find_nonalp(x))
data_clean[data_clean["nonalp"]!=""][["target", "nonalp"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>nonalp</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>[,, ., ., ., ., ., ., ., .]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>[., ., ., ., ., .]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>[., (, ), &amp;, ', ']</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>[., ., ., ., ., .]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>[', ,]</td>
    </tr>
  </tbody>
</table>
</div>



***

### Retrieve punctuations from sentence

* **find_punct(text)**: Signos de puntuación.



```python
from mlearner.nlp.helpers import find_punct
```


```python
data_clean['find_punct'] = dataset.data['text'].apply(lambda x : find_punct(x))
data_clean[data_clean["find_punct"]!=""][["target", "find_punct"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>find_punct</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>[,, ., ., ., ., ., ., ., .]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>[., ., ., ., ., .]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>[., (, ), &amp;, ', ']</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>[., ., ., ., ., .]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>[', ,]</td>
    </tr>
  </tbody>
</table>
</div>



***

### Unique Char

* **unique_char(sentence)**: Elimina los caracteres repetidos de una palabra.



```python
from mlearner.nlp.helpers import unique_char
```


```python
sentence="I lovee Machinee learning!"
unique_char(sentence)
```




    'I love Machine learning!'



***

### Prices

* **find_coin(text, symbol="$")**: Búsqueda de precios en el texto



```python
from mlearner.nlp.helpers import find_coin
```


```python
data_clean['find_coin$'] = dataset.data['text'].apply(lambda x : find_coin(x, symbol="$"))
data_clean[data_clean["find_coin$"]!=""][["target", "find_coin$"]].head(2)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>find_coin$</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>60</th>
      <td>ham</td>
      <td>$1</td>
    </tr>
    <tr>
      <th>123</th>
      <td>spam</td>
      <td>$350</td>
    </tr>
  </tbody>
</table>
</div>




```python
dataset.data['text'].iloc[60]
```




    "Your gonna have to pick up a $1 burger for yourself on your way home. I can't even move. Pain is killing me."



***

### Numbers great

* **num_great(text)**: Búsqueda de números mayores a 930.



```python
from mlearner.nlp.helpers import num_great
```


```python
data_clean['num_great'] = dataset.data['text'].apply(lambda x : num_great(x))
data_clean[data_clean["num_great"]!=""][["target", "num_great"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>num_great</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>2005 87121 8452810075</td>
    </tr>
    <tr>
      <th>8</th>
      <td>spam</td>
      <td>9061701461</td>
    </tr>
    <tr>
      <th>9</th>
      <td>spam</td>
      <td>8002986030</td>
    </tr>
    <tr>
      <th>11</th>
      <td>spam</td>
      <td>87575</td>
    </tr>
    <tr>
      <th>12</th>
      <td>spam</td>
      <td>81010 4403</td>
    </tr>
  </tbody>
</table>
</div>



***

### Numbers less

* **num_less(text)**: Búsqueda de números menores a 930.



```python
from mlearner.nlp.helpers import num_less
```


```python
data_clean['num_less'] = dataset.data['text'].apply(lambda x : num_less(x))
data_clean[data_clean["num_less"]!=""][["target", "num_less"]].tail(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>num_less</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>5557</th>
      <td>ham</td>
      <td>4 2 2 4</td>
    </tr>
    <tr>
      <th>5564</th>
      <td>ham</td>
      <td>2</td>
    </tr>
    <tr>
      <th>5565</th>
      <td>ham</td>
      <td>6</td>
    </tr>
    <tr>
      <th>5568</th>
      <td>spam</td>
      <td>2</td>
    </tr>
    <tr>
      <th>5569</th>
      <td>spam</td>
      <td>2 2</td>
    </tr>
  </tbody>
</table>
</div>



***

### Find Dates

* **find_dates(text)**: Búsqueda de fechas [mm-dd-yyyy]



```python
from mlearner.nlp.helpers import find_dates
```


```python
sentence="Todays date is 04/28/2020 for format mm/dd/yyyy, not 28/04/2020"
find_dates(sentence)
```




    [('04', '28', '2020')]




```python
data_clean['find_dates'] = dataset.data['text'].apply(lambda x : find_dates(x))
```

***

### Only Words

* **only_words(text)**: Eliminar los números del texto.



```python
from mlearner.nlp.helpers import only_words
```


```python
data_clean['only_words'] = dataset.data['text'].apply(lambda x : only_words(x))
data_clean[data_clean["only_words"]!=""][["target", "only_words"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>only_words</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>Go until jurong point crazy Available only in ...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>Ok lar Joking wif u oni</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>Free entry in a wkly comp to win FA Cup final ...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>U dun say so early hor U c already then say</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>Nah I don t think he goes to usf he lives arou...</td>
    </tr>
  </tbody>
</table>
</div>



***

### Search Key

* **search_string(text, key)**: Comprobar existencia de palabras en la frase.



```python
from mlearner.nlp.helpers import search_string
```


```python
data_clean['search_string'] = dataset.data['text'].apply(lambda x : search_string(x,' day '))
data_clean[data_clean["search_string"]==True][["target", "search_string"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>search_string</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>163</th>
      <td>ham</td>
      <td>True</td>
    </tr>
    <tr>
      <th>252</th>
      <td>ham</td>
      <td>True</td>
    </tr>
    <tr>
      <th>315</th>
      <td>ham</td>
      <td>True</td>
    </tr>
    <tr>
      <th>359</th>
      <td>ham</td>
      <td>True</td>
    </tr>
    <tr>
      <th>365</th>
      <td>ham</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>




```python
data_clean["text"].iloc[163]
```




    "I'm so in love with you. I'm excited each day i spend with you. You make me so happy."



***

### pick only key sentence

* **pick_only_key_sentence(text, keyword)**: Devuelve las frases que contiene la palabra (Keyword) seleccionada.



```python
from mlearner.nlp.helpers import pick_only_key_sentence
```


```python
data_clean['pick_only_key_sentence'] = dataset.data['text'].apply(lambda x : pick_only_key_sentence(x,' day '))
data_clean[data_clean["pick_only_key_sentence"]!=""][["target", "pick_only_key_sentence"]].iloc[163:165]
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>pick_only_key_sentence</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>163</th>
      <td>ham</td>
      <td>[ I'm excited each day i spend with you]</td>
    </tr>
    <tr>
      <th>164</th>
      <td>spam</td>
      <td>[]</td>
    </tr>
  </tbody>
</table>
</div>



***

### pick unique sentence

* **pick_unique_sentence(text)**: Elimina frases duplicadas


```python
from mlearner.nlp.helpers import pick_unique_sentence
```


```python
sentence="I thank doctors\nDoctors are working very hard in this pandemic situation\nI thank doctors"
pick_unique_sentence(sentence)
```




    ['Doctors are working very hard in this pandemic situation', 'I thank doctors']




```python
data_clean['pick_unique_sentence'] = dataset.data['text'].apply(lambda x : pick_unique_sentence(x))
```

***

### Capital words

* **find_capital(text)**: Búsqueda de palabras con primera letra en mayúscula.


```python
from mlearner.nlp.helpers import find_capital
```


```python
data_clean['find_capital'] = dataset.data['text'].apply(lambda x : find_capital(x))
data_clean[data_clean["find_capital"]!=""][["target", "find_capital"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>find_capital</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>[Go, Available, Cine]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>[Ok, Joking]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>[Free, FA, Cup, May, Text, FA]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>[Nah]</td>
    </tr>
  </tbody>
</table>
</div>



***

### Remove tag html

* **remove_tag(text)**: Elimina los tags de html.


```python
from mlearner.nlp.helpers import remove_tag
```


```python
sentence="Markdown sentences can use <br> for breaks and <i></i> for italics"
remove_tag(sentence)
```




    'Markdown sentences can use  for breaks and  for italics'




```python
data_clean['remove_tag'] = dataset.data['text'].apply(lambda x : remove_tag(x))
```

***

### Mac address 

* **mac_add(text)**: Búsqueda de _Mac address_ en el texto


```python
from mlearner.nlp.helpers import mac_add
```


```python
sentence="MAC ADDRESSES of this laptop - 00:24:17:b1:cc:cc. Other details will be mentioned"
mac_add(sentence)
```




    ['00:24:17:b1:cc:cc']




```python
data_clean['mac_add'] = dataset.data['text'].apply(lambda x : mac_add(x))
```

***

### IP address 

* **ip_add(text)**: Búsqueda de _IP address_ en el texto


```python
from mlearner.nlp.helpers import ip_add
```


```python
sentence="An example of ip address is 125.16.100.1"
ip_add(sentence)
```




    ['125.16.100.1']




```python
data_clean['ip_add'] = dataset.data['text'].apply(lambda x : ip_add(x))
```

***

### Extract number of subwords

* **subword(string, sub)**: Devuelve el número de veces que aparece la raíz de la palabra.


```python
from mlearner.nlp.helpers import subword
```


```python
sentence = 'Fundamentalism and constructivism are important skills'
subword(sentence,'ism') # change subword and try for others
```




    2




```python
data_clean['subword'] = dataset.data['text'].apply(lambda x : subword(x, "on"))
data_clean[["target", "text", "subword"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>text</th>
      <th>subword</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>Go until jurong point, crazy.. Available only ...</td>
      <td>2</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>Ok lar... Joking wif u oni...</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>Free entry in 2 a wkly comp to win FA Cup fina...</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>U dun say so early hor... U c already then say...</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>Nah I don't think he goes to usf, he lives aro...</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>



***

### Valid latitude & longitude

* **lat_lon(string)**: Devuelve si el dato de Latitud y longitud es correcto.


```python
from mlearner.nlp.helpers import lat_lon
```


```python
lat_lon('28.6466772,76.8130649', display=True)
lat_lon('2324.3244,3423.432423', display=True)
```

    [28.6466772,76.8130649] is valid latitude & longitude
    [2324.3244,3423.432423] is not a valid latitude & longitude
    




    False




```python
data_clean['lat_lon'] = dataset.data['text'].apply(lambda x : lat_lon(x))
data_clean[["target", "text", "lat_lon"]].head(5)
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>text</th>
      <th>lat_lon</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ham</td>
      <td>Go until jurong point, crazy.. Available only ...</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ham</td>
      <td>Ok lar... Joking wif u oni...</td>
      <td>False</td>
    </tr>
    <tr>
      <th>2</th>
      <td>spam</td>
      <td>Free entry in 2 a wkly comp to win FA Cup fina...</td>
      <td>False</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ham</td>
      <td>U dun say so early hor... U c already then say...</td>
      <td>False</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ham</td>
      <td>Nah I don't think he goes to usf, he lives aro...</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>



***

### Valid latitude & longitude

* **find_domain(string)**: Devuelve si el dato de Latitud y longitud es correcto.


```python
from mlearner.nlp.helpers import find_domain
```


```python
data_clean['find_domain'] = dataset.data['text'].apply(lambda x : find_domain(x))
data_clean[["target", "text", "find_domain"]].iloc[10:15]
```




<div>

<table border="0" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>target</th>
      <th>text</th>
      <th>find_domain</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>10</th>
      <td>ham</td>
      <td>I'm gonna be home soon and i don't want to tal...</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>11</th>
      <td>spam</td>
      <td>SIX chances to win CASH! From 100 to 20,000 po...</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>12</th>
      <td>spam</td>
      <td>URGENT! You have won a 1 week FREE membership ...</td>
      <td>[www.dbuk]</td>
    </tr>
    <tr>
      <th>13</th>
      <td>ham</td>
      <td>I've been searching for the right words to tha...</td>
      <td>[]</td>
    </tr>
    <tr>
      <th>14</th>
      <td>ham</td>
      <td>I HAVE A DATE ON SUNDAY WITH WILL!!</td>
      <td>[]</td>
    </tr>
  </tbody>
</table>
</div>




```python
data_clean["text"].iloc[12]
```




    'URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18'



***

## Conclusiones

Hemos podido comprobar la utilidad de estos módulos en cuanto al procesado del texto para la extracción de características o para su limpieza. 

En relación a la extracción de características, con este ejemplo se puede observar como la categoría SPAM contiene características que los HAM no suelen contener, tales como: _Números largos, urls, dominios, precios, etc…_

Con ello se podría recurrir a otras técnicas de machine learning para apoyar en la decisión de un modelo NLP exclusivo.

```python
data_clean.T
```

![png](images/dataclean1.png)

![png](images/dataclean2.png)