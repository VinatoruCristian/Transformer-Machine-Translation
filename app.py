import csv
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
from motor import load, predict, tokens, display_text

st.set_page_config(page_title='Traducător EN–FR',page_icon='📖',layout='wide')
st.markdown("""<style>
.block-container{max-width:1120px;padding-top:3rem;padding-bottom:3rem}
h1{letter-spacing:-1.6px} h3{letter-spacing:-.4px}
div[data-testid="stVerticalBlockBorderWrapper"]{background:white}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def models():
    return {h:load(h) for h in (1,4)}

@st.cache_data
def rows(name):
    with Path(__file__).with_name(name+'.tsv').open(encoding='utf8') as f:
        return list(csv.reader(f,delimiter='\t'))

def example(sentence):
    st.session_state.source=sentence
    st.session_state.submitted=sentence

def translator():
    bundles=models()
    if 'source' not in st.session_state:
        example('I like my job.')
    with st.container(border=True):
        with st.form('translate',border=False):
            a,b=st.columns([5,1],vertical_alignment='bottom')
            sentence=a.text_input('Engleză',key='source',max_chars=120)
            with b:
                if st.form_submit_button('Tradu',type='primary',width='stretch'):
                    st.session_state.submitted=sentence
        sentence=st.session_state.submitted
        st.caption('Scrie 2–5 cuvinte simple. Aplicația adaugă punctul final dacă lipsește.')
        cols=st.columns(4)
        for col,s in zip(cols,['I like my job.','I see a book.','I need time.','I talk to myself.']):
            col.button(s,on_click=example,args=(s,),width='stretch')
    words=tokens(sentence)
    if not words or not any(w.isalpha() for w in words):
        st.info('Introdu o propoziție în engleză.')
        return
    if words[-1]!='.': words.append('.')
    if not 3<=len(words)<=6 or '.' in words[:-1]:
        st.warning('Folosește o singură propoziție de 3–6 tokenuri, inclusiv punctuația.')
        return
    missing=sorted(set(words)-set(bundles[1][1]))
    if missing:
        st.warning('În afara vocabularului: '+', '.join(missing)+'. Modelul le înlocuiește cu UNK. Traducerea poate pierde sensul.')
    answers={h:predict(model,words) for h,model in bundles.items()}
    for col,h in zip(st.columns(2),(1,4)):
        with col.container(border=True):
            st.caption('FRANCEZĂ   /   '+('1 cap de atenție' if h==1 else '4 capete de atenție'))
            st.subheader(display_text(answers[h][0]) or 'Fără rezultat')
    ref=next((r for s,r,*_ in rows('test') if s==' '.join(words)),None)
    if ref: st.write('**Referință Tatoeba**  ·  '+display_text(ref.split()))
    st.divider()
    a,b=st.columns([3,2],vertical_alignment='center')
    a.subheader('Atenție între cuvinte')
    mode=b.selectbox('Afișare', ['4 capete · media','Model cu 1 cap']+[f'4 capete · capul {i}' for i in range(1,5)],label_visibility='collapsed')
    labels,w=answers[1 if mode=='Model cu 1 cap' else 4]
    if not labels: return
    z=w[int(mode[-1])-1] if 'capul' in mode else w.mean(0)
    x=['BOS']+words+['EOS']
    fig=go.Figure(go.Heatmap(z=z,x=list(range(len(x))),y=list(range(len(labels))),
        colorscale=[[0,'#EDF4F7'],[.45,'#76C7B5'],[1,'#06475B']],zmin=0,zmax=1,
        texttemplate='%{z:.2f}',textfont=dict(size=14),xgap=3,ygap=3,
        customdata=[[f'{word} → {label}' for word in x] for label in labels],
        hovertemplate='%{customdata}<br>Pondere: %{z:.4f}<extra></extra>',showscale=False))
    fig.update_xaxes(tickvals=list(range(len(x))),ticktext=x,side='top',fixedrange=True)
    fig.update_yaxes(tickvals=list(range(len(labels))),ticktext=labels,autorange='reversed',fixedrange=True)
    fig.update_layout(height=75+45*len(labels),margin=dict(l=12,r=12,t=42,b=8),font=dict(size=15,color='#142E46'))
    st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
    st.caption('Coloane · intrarea în engleză. Rânduri · tokenurile generate în franceză. Nuanțele închise indică ponderi mai mari. BOS și EOS marchează începutul și sfârșitul.')

def results():
    from sacrebleu.metrics import BLEU
    test=rows('test')
    hist=rows('istoric')
    st.subheader('Evaluare pe 300 de propoziții')
    st.caption('Scorurile folosesc predicțiile salvate pe întregul set de test, cu tokenizarea proiectului.')
    chart=go.Figure()
    for col,h,j,color in zip(st.columns(2),(1,4),(2,3),('#17385A','#008877')):
        score=BLEU(tokenize='none',force=True).corpus_score([r[j] for r in test],[[r[1] for r in test]]).score
        name='1 cap' if h==1 else '4 capete'
        with col.container(border=True):
            st.metric(name,f'{score:.2f} BLEU')
            st.write(f'{sum(r[j]==r[1] for r in test)} potriviri exacte din 300')
        chart.add_scatter(x=[int(i) for k,i,v in hist if int(k)==h],y=[float(v) for k,i,v in hist if int(k)==h],name=name,line=dict(color=color,width=3))
    st.subheader('Pierderea pe validare')
    chart.update_layout(xaxis_title='Epoca',yaxis_title='Entropie încrucișată',height=350,margin=dict(t=20))
    st.plotly_chart(chart,width='stretch')
    st.write('Ambele modele ating minimul în epoca 13. Diferența BLEU provine dintr-o singură rulare pe enunțuri scurte. BLEU nu este un procent de traduceri corecte.')
    st.download_button('Descarcă cele 300 de exemple', 'Engleză\tReferință\t1 cap\t4 capete\n'+Path(__file__).with_name('test.tsv').read_text(encoding='utf8'),'comparatie.tsv','text/tab-separated-values')

st.title('Traducător engleză–franceză')
st.caption('Transformer experimental   ·   2.959 de perechi Tatoeba   ·   180.301 parametri per model')
tab1,tab2=st.tabs(['Traducere și atenție','Rezultate experimentale'])
with tab1: translator()
with tab2: results()
