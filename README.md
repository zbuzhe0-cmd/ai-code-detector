# AI Code Detector

Ғабдуллаұлы Дінмұхаммед, ИМАЖ 611 тобының «Машиналық оқыту» пәні бойынша жұмыс істейтін прототипі.

Жоба Python кодының адам немесе AI тарапынан жазылу ықтималдығын бағалайды. Модель стильдік белгілерді, AST құрылымын және символдық TF-IDF белгілерін біріктіреді. Нәтиже авторлықтың дәлелі емес.

## Іске қосу

```powershell
cd ai_code_detector
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Браузерде ашылатын мекенжай әдетте `http://localhost:8501` болады.

## Render-ге жариялау

1. Осы папканы GitHub репозиторийіне жүктеңіз.
2. Render ішінде **New → Blueprint** таңдаңыз.
3. Репозиторийді байланыстырыңыз. Render `render.yaml` файлын өзі оқиды.
4. Deploy аяқталғаннан кейін қосымша `https://...onrender.com` мекенжайында ашылады.

Егер Web Service қолмен құрылса:

- Build Command: `pip install -r requirements.txt`
- Start Command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`

## Құрылымы

- `features.py` — код белгілерін шығару;
- `train_model.py` — демонстрациялық дерек пен модельді оқыту;
- `app.py` — Streamlit интерфейсі;
- `models/detector.joblib` — оқытылған модель;
- `test_detector.py` — негізгі тесттер.

## Маңызды шектеу

Қоса берілген модель демонстрациялық синтетикалық деректе оқытылады. Ғылыми эксперимент үшін DroidCollection немесе AICD Bench тәрізді тексерілген деректерді қосып, есеп және генератор бойынша бөлек сыртқы тест жүргізу қажет.
