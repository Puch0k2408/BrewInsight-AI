"""Local, blinded complaint-aspect annotation and offline scoring. Run with Streamlit."""
import json
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import precision_recall_fscore_support
from brewinsight.data import ASPECTS

ROOT = Path('artifacts')
PREDICTIONS = {
    'Qwen 2.5 7B': 'llm_qwen25_7b_300.csv',
    'Qwen3 4B': 'llm_qwen3_4b_300.csv',
    'GPT-OSS 20B': 'llm_gptoss_20b_300.csv',
}
GOLD = ROOT / 'aspect_gold.csv'
LABELS_RU = {'taste':'Вкус', 'aroma':'Запах / аромат', 'appearance':'Внешний вид продукта', 'mouthfeel':'Текстура / ощущение во рту', 'price':'Цена', 'packaging':'Упаковка', 'other':'Другая явная жалоба'}


def load_sample(root=ROOT):
    frames = {name: pd.read_csv(root / file, dtype={'review_id':str}) for name,file in PREDICTIONS.items()}
    base = next(iter(frames.values()))
    if len(base)!=300 or not base.review_id.is_unique or base.gold.value_counts().to_dict()!={'positive':100,'neutral':100,'negative':100}:
        raise ValueError('Ожидается сбалансированный benchmark на 300 уникальных отзывах.')
    for name, df in frames.items():
        if df.review_id.tolist()!=base.review_id.tolist() or df.gold.tolist()!=base.gold.tolist() or df.complaints.isna().any():
            raise ValueError(f'Несовпадение выборки или отсутствуют предсказания: {name}')
    sample = pd.concat([g.sample(10,random_state=2026) for _,g in base.groupby('gold')]).sample(frac=1,random_state=2026)
    texts = pd.read_csv(root/'test.csv',dtype={'review_id':str},usecols=['review_id','text'])
    sample = sample[['review_id']].merge(texts,on='review_id',validate='one_to_one',how='left')
    if sample.text.isna().any(): raise ValueError('Не найдены исходные тексты.')
    return sample, frames


def parse_aspects(raw):
    x=json.loads(raw)
    if not isinstance(x,list) or any(not isinstance(a,str) or a not in ASPECTS for a in x) or len(set(x))!=len(x):
        raise ValueError('Некорректный список категорий.')
    return x


def score(gold, frames):
    if not gold.review_id.is_unique or len(gold)==0: raise ValueError('Нужны уникальные размеченные отзывы.')
    encoder=MultiLabelBinarizer(classes=list(ASPECTS)); encoder.fit([[]])
    out=[]
    for name, df in frames.items():
        merged=gold.merge(df[['review_id','complaints']],on='review_id',suffixes=('_gold','_pred'),validate='one_to_one')
        if len(merged)!=len(gold): raise ValueError(f'Не все отзывы присутствуют в {name}')
        y=encoder.transform(merged.complaints_gold.map(parse_aspects)); pred=encoder.transform(merged.complaints_pred.map(parse_aspects))
        p,r,f,_=precision_recall_fscore_support(y,pred,average='micro',zero_division=0)
        out.append({'model':name,'n':len(merged),'precision_micro':float(p),'recall_micro':float(r),'f1_micro':float(f),'gold_positive_aspects':int(y.sum()),'predicted_positive_aspects':int(pred.sum())})
    return pd.DataFrame(out)


def main():
    import streamlit as st
    st.set_page_config(page_title='BrewInsight · Разметка',layout='wide')
    st.title('Ручная разметка жалоб')
    st.caption('Оценки покупателей и ответы моделей скрыты. Отмечай только явно выраженные негативные аспекты; допускается несколько категорий.')
    try:
        sample,frames=load_sample()
        gold=pd.read_csv(GOLD,dtype={'review_id':str}) if GOLD.exists() else pd.DataFrame(columns=['review_id','complaints'])
        if not gold.review_id.is_unique or not set(gold.review_id)<=set(sample.review_id): raise ValueError('Существующая разметка не соответствует выборке. Сохрани её отдельно перед новой разметкой.')
        saved={r.review_id:parse_aspects(r.complaints) for r in gold.itertuples()}
    except (OSError,ValueError,KeyError) as e:
        st.error(str(e)); st.stop()
    ids=sample.review_id.tolist(); st.progress(len(saved)/len(ids),text=f'Размечено {len(saved)} из {len(ids)}')
    if 'annotation_index' not in st.session_state:
        st.session_state.annotation_index=next((i for i,x in enumerate(ids) if x not in saved),0)
    idx=st.selectbox('Отзыв',range(len(ids)),format_func=lambda i:f'{i+1} / {len(ids)}'+(' ✓' if ids[i] in saved else ''),key='annotation_index')
    rid=ids[idx]
    st.text(sample.iloc[idx].text)
    with st.form('annotation_'+rid):
        aspects=st.multiselect('Явные жалобы (оставь пустым, если жалоб нет)',list(ASPECTS),default=saved.get(rid,[]),format_func=lambda a:LABELS_RU[a])
        confirmed=st.checkbox('Я прочитал отзыв и подтверждаю выбранные категории, включая пустой список.')
        submitted=st.form_submit_button('Сохранить разметку')
    if submitted:
        if not confirmed: st.warning('Подтверди разметку.')
        else:
            saved[rid]=aspects
            updated=pd.DataFrame([{'review_id':x,'complaints':json.dumps(saved[x])} for x in ids if x in saved])
            tmp=GOLD.with_suffix('.tmp'); updated.to_csv(tmp,index=False); tmp.replace(GOLD)
            st.rerun()
    if len(saved)==len(ids):
        st.success('Разметка завершена. Оценка вычисляется локально, без API.')
        result=score(gold,frames); st.dataframe(result)
        (ROOT/'aspect_metrics.json').write_text(result.to_json(orient='records',indent=2),encoding='utf-8')
        st.caption('Пилотная оценка: 30 отзывов, один разметчик, выборка сбалансирована по звёздочным меткам. Не оценка всего потока.')

if __name__=='__main__': main()
