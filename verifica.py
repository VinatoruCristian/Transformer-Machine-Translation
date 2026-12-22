from streamlit.testing.v1 import AppTest
from motor import *
import csv
rows=list(csv.reader(open('test.tsv',encoding='utf8'),delimiter='\t'))
for h,j in [(1,2),(4,3)]:
    m,s,t=load(h)
    a,w=translate(m,encode([r[0].split() for r in rows],s),t)
    print(h,sum(x==r[j] for x,r in zip(a,rows)))
    assert all(x==r[j] for x,r in zip(a,rows))
at=AppTest.from_file('app.py',default_timeout=45).run()
print(at.exception,[x.value for x in at.metric],[x.value for x in at.subheader])
assert not at.exception
for s in ['I need time.','I like my job','I love xxyyzz.','','I want to go to the store.']:
    at.text_input[0].set_value(s)
    at.button[0].click().run()
    print(s,[x.value for x in at.warning])
    assert not at.exception
at.button[1].click().run()
at.selectbox[0].select('4 capete · capul 3').run()
assert not at.exception
