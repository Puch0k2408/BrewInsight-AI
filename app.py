"""BrewInsight AI — local review analytics and reproducible model evaluation."""
from pathlib import Path
import json
import hashlib
import os
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib
from dotenv import load_dotenv
from brewinsight.llm import Client
from brewinsight.reporting import load_comparisons, comparison_rows

load_dotenv()
st.set_page_config(page_title='BrewInsight AI', page_icon='📊', layout='wide')
P = Path('artifacts')
LABELS = {'negative':'Негативные','neutral':'Нейтральные','positive':'Позитивные'}
COLORS = {'Негативные':'#C75B52','Нейтральные':'#A3A6B0','Позитивные':'#269568'}
ASPECTS = {'taste':'Вкус','aroma':'Аромат','appearance':'Внешний вид','mouthfeel':'Текстура','price':'Цена','packaging':'Упаковка','other':'Другое'}


def chart(fig):
    fig.update_layout(margin=dict(l=12,r=12,t=52,b=12), legend_title_text='', font_size=13)
    st.plotly_chart(fig, width='stretch')


def matrix(metric):
    names = [LABELS.get(x,x) for x in metric['label_order']]
    chart(px.imshow(metric['confusion_matrix'], x=names, y=names, text_auto=True, color_continuous_scale='Teal',
                    labels={'x':'Предсказание','y':'Метка по оценке','color':'Отзывы'}, title='Матрица ошибок'))


def show_overview(d):
    st.subheader('Обзор обратной связи')
    choices=sorted(d['style'].dropna().unique())
    selected=st.sidebar.multiselect('Категории', choices, default=choices)
    dates=st.sidebar.date_input('Период',value=(d.date.min().date(),d.date.max().date()))
    minimum=st.sidebar.slider('Минимум отзывов для рейтинга', 1, 50, 5)
    d=d[d['style'].isin(selected)]
    if isinstance(dates,(tuple,list)) and len(dates)==2:
        d=d[d.date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
    if d.empty:
        st.info('Нет отзывов по выбранным фильтрам.'); return
    a,b,c,e=st.columns(4)
    a.metric('Отзывы',f'{len(d):,}'.replace(',',' ')); b.metric('Товары',d.product_id.nunique()); c.metric('Средняя оценка',f'{d.overall.mean():.2f} / 5'); e.metric('Негативные',f'{d.label.eq("negative").mean():.1%}')
    a,b=st.columns(2)
    with a:
        counts=d.label.value_counts().reindex(LABELS,fill_value=0).rename_axis('label').reset_index(name='count')
        counts['Тональность']=counts.label.map(LABELS)
        chart(px.bar(counts,x='Тональность',y='count',color='Тональность',color_discrete_map=COLORS,text='count',labels={'count':'Отзывы'},title='Распределение оценок'))
    with b:
        monthly=d.assign(month=d.date.dt.to_period('M').astype(str),negative=d.label.eq('negative')).groupby('month',as_index=False).agg(share=('negative','mean'),n=('negative','size'))
        fig=px.line(monthly,x='month',y='share',markers=True,hover_data=['n'],labels={'month':'Месяц','share':'Доля негативных','n':'Отзывы'},title='Динамика негативных отзывов')
        fig.update_yaxes(tickformat='.0%',rangemode='tozero'); chart(fig)
        st.caption('Малые месячные выборки дают нестабильные доли; отсутствующие месяцы не заполняются.')
    rank=d.groupby(['product_id','product'],as_index=False).agg(reviews=('label','size'),negative=('label',lambda x:x.eq('negative').sum()),rating=('overall','mean'))
    rank['share']=rank.negative/rank.reviews
    rank=rank[rank.reviews>=minimum].sort_values(['share','reviews'],ascending=False)
    st.subheader('Приоритеты ручной проверки')
    st.caption('Ранжирование по доле низких оценок, а не доказательство дефекта продукции.')
    if not rank.empty:
        st.dataframe(rank[['product','reviews','negative','share','rating']].rename(columns={'product':'Товар','reviews':'Отзывы','negative':'Негативные','share':'Доля','rating':'Оценка'}),hide_index=True,width='stretch',column_config={'Доля':st.column_config.NumberColumn(format='percent'),'Оценка':st.column_config.NumberColumn(format='%.2f')})
        top=rank.iloc[0]; st.info(f'Первый кандидат на проверку: {top['product']} ({top.negative} из {top.reviews} низких оценок). Сотруднику следует прочитать исходные отзывы и проверить контекст.')
    else: st.info('Недостаточно отзывов для выбранного порога.')
    with st.expander('Посмотреть исходные отзывы (до 100)'):
        st.dataframe(d[['date','product','text','overall','label']].head(100),hide_index=True,width='stretch')


def show_sql():
    st.subheader('SQL-аналитика')
    st.caption('Отчёты по полному набору данных; фильтры обзора на них не влияют. Таблицы выгружены из базы при запуске ETL.')
    for name,title in [('product_ranking','Рейтинг товаров'),('monthly_trends','Динамика по категориям')]:
        st.markdown('### '+title)
        table=pd.read_csv(P/f'{name}.csv'); st.dataframe(table,width='stretch',hide_index=True)
        st.download_button('Скачать CSV',table.to_csv(index=False),file_name=name+'.csv',key=name)
        with st.expander('SQL-запрос'): st.code((Path('sql')/f'{name}.sql').read_text(encoding='utf-8'),language='sql')


def show_stats(m):
    st.subheader('Классический ML и статистика')
    st.caption(f"Полная тестовая выборка: {m['test_rows']} отзывов; обучение: {m['train_rows']}. Разделение по товарам.")
    a,b,c=st.columns(3); a.metric('Most frequent Macro-F1',f"{m['baseline']['macro_f1']:.3f}"); b.metric('LogReg Macro-F1',f"{m['tfidf_logreg']['macro_f1']:.3f}"); c.metric('Удалено дубликатов',m['quality']['duplicate_rows'])
    matrix(m['tfidf_logreg'])
    s=m['statistics']; st.markdown('### Корреляция и линейная регрессия')
    st.caption(s.get('hypothesis',''))
    a,b,c=st.columns(3)
    for col,key,title in [(a,'pearson_r','Pearson r'),(b,'p_value','p-value'),(c,'r_squared','R²')]:
        v=s.get(key); col.metric(title,f'{v:.4g}' if isinstance(v,(float,int)) else '—')
    st.warning('Корреляция не доказывает причинность. Даже статистически значимая связь может быть практически несущественной.')
    with st.expander('Подробности эксперимента'): st.json(s); st.json(m['quality'])


def show_text():
    st.subheader('Анализ отдельного отзыва')
    review=st.text_area('Текст отзыва (модели проверялись на английском)',max_chars=12000,height=150)
    options={'ml':'TF-IDF + Logistic Regression','ollama':'Ollama · '+(os.getenv('OLLAMA_MODEL') or 'qwen2.5:7b'),'groq':'Groq · GPT-OSS','openai':'OpenAI API','kimi':'Kimi API'}
    provider=st.selectbox('Модель',list(options),format_func=options.get)
    external=provider in ('groq','openai','kimi')
    if provider=='ollama': st.caption('Локальный API Windows: запустите ollama serve. В Docker этот адаптер не подключён к хосту.')
    consent=st.checkbox('Разрешаю передачу текста внешнему API, понимаю возможную стоимость. Не отправляю персональные или конфиденциальные данные.',disabled=not external)
    if st.button('Проанализировать',type='primary',disabled=not review.strip() or (external and not consent)):
        try:
            with st.spinner('Выполняется анализ…'):
                result={'sentiment':joblib.load(P/'model.joblib').predict([review])[0]} if provider=='ml' else Client(provider).classify(review)
            st.metric('Тональность',LABELS.get(result['sentiment'],result['sentiment']))
            if provider=='ml': st.caption('Классический ML не извлекает аспекты жалоб.')
            else:
                st.write('Категории жалоб: '+(', '.join(ASPECTS.get(x,x) for x in result['complaints']) or 'Не выделены'))
                st.metric('Задержка',f"{result['latency_ms']:.0f} мс")
                with st.expander('Структурированный ответ'): st.json(result)
        except Exception as exc:
            st.error(f'Ошибка анализа: {type(exc).__name__}. Проверьте конфигурацию и доступность модели.')


def show_benchmark(m):
    st.subheader('Сравнение моделей')
    groups,warnings=load_comparisons(P,m['source'])
    if warnings:
        with st.expander('Пропущенные или несовместимые отчёты'): st.write('\n\n'.join(warnings))
    if not groups:
        st.info('Для текущей тестовой выборки нет сохранённых результатов LLM. Запустите benchmark в локальной среде.'); return
    key=st.selectbox('Тестовая выборка',sorted(groups,reverse=True),format_func=lambda k:f'{k[0]} отзывов · {k[1][:10]}…')
    group=groups[key]; df=comparison_rows(group)
    st.caption('Сравниваются только отчёты с одинаковым хешем, соответствующим текущему test.csv. Метки получены из оценок; выборка сбалансирована искусственно.')
    a,b,c=st.columns(3); a.metric('Лучший Macro-F1',f"{df.iloc[0]['Macro-F1']:.3f}"); b.metric('Отзывов на модель',key[0]); c.metric('Моделей',len(df)); st.write('Лидер на этой выборке: **'+df.iloc[0]['Модель']+'**')
    fig=px.bar(df,x='Macro-F1',y='Модель',orientation='h',text_auto='.3f',color_discrete_sequence=['#269568'],title='Сравнение Macro-F1'); fig.update_xaxes(range=[0,1]); fig.update_yaxes(autorange='reversed'); chart(fig)
    st.dataframe(df.round(4),hide_index=True,width='stretch')
    names=['TF-IDF + Logistic Regression',*group]
    model=st.selectbox('Матрица ошибок',names)
    metric=next(iter(group.values()))['ml_all'] if model==names[0] else group[model]['llm_all_including_failures']
    matrix(metric)
    if any(r['coverage']<1 for r in group.values()): st.warning('Некоторые API-вызовы неуспешны; Macro-F1 включает их, а матрица 3×3 может не отображать ошибки вызова.')
    st.caption('Задержка LLM — медиана успешных запросов, без интервала ограничения частоты. Время LogReg в этом benchmark не измерялось.')
    if (P/'aspect_metrics.json').exists() and key[0]==300:
        with st.expander('Пилотная ручная оценка категорий жалоб'):
            try:
                from annotate_reviews import load_sample, score
                sample,frames=load_sample(P); gold=pd.read_csv(P/'aspect_gold.csv',dtype={'review_id':str})
                if any(hashlib.sha256(json.dumps(f.review_id.tolist()).encode()).hexdigest()!=key[1] for f in frames.values()): raise ValueError('Хеш CSV-предсказаний не совпадает')
                if len(gold)!=30 or set(gold.review_id)!=set(sample.review_id): raise ValueError('Неполная разметка')
                if not {'qwen2.5:7b · ollama','qwen3:4b · ollama','openai/gpt-oss-20b · groq'}<=set(group): raise ValueError('Нет трёх сопоставимых отчётов')
                actual=score(gold,frames)
                chart(px.bar(actual,x='model',y='f1_micro',text_auto='.3f',labels={'model':'Модель','f1_micro':'Aspect Micro-F1'},title='Извлечение жалоб'))
                st.dataframe(actual.round(4),hide_index=True,width='stretch'); st.caption('30 отзывов, один разметчик; не оценка всего потока. Метрики пересчитаны без API.')
            except (ImportError,OSError,ValueError,KeyError) as exc: st.info(f'Разметка недоступна или несовместима: {type(exc).__name__}.')
    st.info('Рекомендация: использовать модели для приоритизации ручного разбора. Сравнивать полноту обнаружения жалоб с нагрузкой от ложных срабатываний.')


st.title('BrewInsight AI')
st.caption('FMCG / Customer feedback intelligence / Исследовательский MVP')
if not (P/'metrics.json').exists():
    st.info('Сначала подготовьте данные: python -m brewinsight.pipeline --demo'); st.stop()
m=json.loads((P/'metrics.json').read_text(encoding='utf-8'))
st.caption('Источник: '+m['source']+' · Тональность по оценкам, не экспертная разметка.')
if m['source']=='synthetic demo': st.warning('Синтетические данные: только демонстрация работоспособности.')
else: st.info('Исторические отзывы о пищевой продукции. Не данные конкретной пивоваренной компании.')
page=st.sidebar.radio('Раздел',['Обзор','SQL-отчёты','Метрики и статистика','Анализ текста','Сравнение моделей'])
if page=='Обзор':
    d=pd.read_csv(P/'clean.csv',dtype={'product_id':str}); d.date=pd.to_datetime(d.date); show_overview(d)
elif page=='SQL-отчёты': show_sql()
elif page=='Метрики и статистика': show_stats(m)
elif page=='Анализ текста': show_text()
else: show_benchmark(m)
