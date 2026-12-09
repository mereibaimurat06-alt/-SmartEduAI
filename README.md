# SmartEdu AI

Қазақстан мектептеріне арналған Flask оқу платформасы. Интерфейс қазақ, орыс және ағылшын тілдерінде жұмыс істейді. Жоба 1–11 сыныптардың негізгі пәндер каталогын және 5-сыныптың екі оқу сценарийін қамтиды.

## Windows PowerShell және VS Code

VS Code ішінде осы қалтаны ашып, **Python: Select Interpreter** арқылы `.venv\Scripts\python.exe` таңдаңыз.

```powershell
py -0p
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
```

Шыққан кілтті `.env` файлындағы `SECRET_KEY` өрісіне қойыңыз. Демонстрация үшін `SMARTEDU_ENV=development` және кемінде 10 таңбалы `DEMO_PASSWORD` орнатыңыз. PowerShell белсендіруіне рұқсат берілсе, `.\.venv\Scripts\Activate.ps1` қолдануға болады. Төмендегі командалар ортаны белсендіруді талап етпейді.

```powershell
.\.venv\Scripts\python.exe translations/build.py
.\.venv\Scripts\python.exe -m flask --app run db upgrade
.\.venv\Scripts\python.exe -m flask --app run seed --demo
.\.venv\Scripts\python.exe run.py
```

[SmartEdu](http://127.0.0.1:5000) мекенжайын ашыңыз. Демо тіркелгілердің құпиясөзі алғашқы seed кезінде `DEMO_PASSWORD` мәнінен алынады.

| Рөл | Email |
| --- | --- |
| Оқушы, 5-сынып | student@smartedu.test |
| 5А мұғалімі | teacher@smartedu.test |
| Әкімші | admin@smartedu.test |

`seed` оқу мазмұнын жаңартады. `seed --demo` development режимінде демо аккаунттарды құрып, бар құпиясөздерді қайта орнатпайды. Тесті іске қосу үшін `.\.venv\Scripts\python.exe -m pytest -q` пәрменін қолданыңыз.

## Оқу бағдарламасы

Каталог — қазақ және орыс тілдеріндегі негізгі жалпы мектеп пәндерін қамтитын пилот. Сыныпқа, оқыту тіліне және бағытқа арналған сәйкестік кестесі бар. Бағыттар бойынша толық бөлек оқу жоспарлары және барлық қосымша пәндер енгізілген жоқ. № 500 бұйрығы оқу жоспарына, № 399 бұйрығы үлгілік бағдарламаларға негіз болады. Сыныптар мен мектеп түріне арналған ресми қосымшалар әр нұсқаға бөлек тексерілуі тиіс. [№ 500 оқу жоспарлары](https://old.adilet.zan.kz/kaz/docs/V1200008170) · [№ 399 оқу бағдарламалары](https://old.adilet.zan.kz/kaz/docs/V2200029767)

| Қолжетімді модуль | Сынып | Тақырып | Сұрақ |
| --- | --- | --- | --- |
| Математика | 5 | Жай бөлшектерді қосу | 30 |
| Ағылшын тілі | 5 | Present Simple | 30 |

Әр тақырыптың үш күрделілік нұсқасы бар. Ағылшын жаттығуларының тілдік мысалдары барлық интерфейс тілінде ағылшын тілінде беріледі. Бейімдеу 0,50 және 0,80 теңшелетін бастапқы эвристикалық шектер мен Beta(2, 2) тұрақтандыруын пайдаланады.

## Датасеттер мен эксперимент

| Дереккөз | Құрылымы және шарттары | Орналастыру |
| --- | --- | --- |
| [ASSISTments Skill Builder 2009–2010](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010) | Түзетілген CSV. `user_id`, `order_id`, `problem_id`, `skill_id`, `correct`, `ms_first_response`. Провайдердің зерттеу шарттары қолданылады. | Түзетілген CSV файлын `data/raw/assistments/skill_builder_corrected.csv` деп сақтаңыз. Осы сеанста файл 61,4 MiB болды. |
| [EdNet](https://github.com/riiid/ednet) | CC BY-NC 4.0, зерттеу үшін. KT1 архиві шамамен 1,2 GB, әр оқушы жеке CSV. `timestamp`, `question_id`, `user_answer`, `elapsed_time`; Contents ішіндегі `questions.csv` дұрыс жауаптар мен skill тегтерін береді. | KT1 және Contents ZIP файлын `data/raw/ednet/` қалтасына салыңыз немесе `python -m ml.download_datasets ednet --download` орындаңыз. Google Drive растау бетін көрсетсе, ресми репозиторий арқылы браузерде жүктеңіз. |
| [Junyi Academy 2015](https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198) | PSLC DataShop шарттары. `user_id, exercise, time_done, time_taken, correct`; жарияланған лог шамамен 25,9 млн жол. | Ресми DataShop бетінен `junyi_ProblemLog_original.csv` алып, `data/raw/junyi/` қалтасына орналастырыңыз. |
| [SciQ](https://huggingface.co/datasets/allenai/sciq) | CC BY-NC 3.0. 13 679 жол, 2,82 MB Parquet жүктемесі. `question`, `correct_answer`, `distractor1–3`, `support`. | Қажет болса, Parquet файлдарын `data/raw/sciq/` қалтасына жүктеңіз. |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | MIT белгісі, конфигурацияға байланысты Parquet көлемі әртүрлі. Негізгі бағандар `question`, `subject`, `choices`, `answer`. | Қажет болса, тиісті пәннің файлдарын `data/raw/mmlu/` қалтасына жүктеңіз. |

SciQ мен MMLU тек мұғалім жасына және оқу мақсатына сай іріктейтін сұрақтар үшін қарастырылады. Олардың оқу тарихы DKT оқытуына кірмейді және бастапқы базаға импортталмаған. Датасеттерді репозиторийге немесе ортақ қалтаға көшіру алдында шарттарын тексеріңіз.

```powershell
py -3.12 -m venv .venv-ml
.\.venv-ml\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv-ml\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__)"
.\.venv-ml\Scripts\python.exe -m ml.preprocess assistments --students 1000
.\.venv-ml\Scripts\python.exe -m ml.eda assistments
.\.venv-ml\Scripts\python.exe -m ml.train assistments --epochs 30
```

`--students 0` барлық оқушыны қамтиды. `--max-events 40` әр оқушының бастапқы 40 әрекетімен шағын пилот жүргізеді. `--raw` және `--output` арқылы көлемді файлдарды бөлек дискіге бағыттауға болады. ASSISTments үшін `timestamp` ретінде уақыт белгісінің орнына түпнұсқа реттілік кілті `order_id` сақталады. EDA толық логты жадқа оқиды, ал preprocessing аралық жазбаларды SQLite арқылы дискіде өңдейді. TensorFlow 2.18.1 native Windows-та CPU режимін, GPU үшін Colab немесе WSL2 ортасын қолдайды. [TensorFlow орнату құжаттамасы](https://www.tensorflow.org/install/pip)

[Colab ноутбугі](notebooks/SmartEdu_AI_Training.ipynb) сол модульдерді пайдаланады. `models/<subject>/dkt.keras` және `metadata.json` жұбы inference-ке қажет. Веб-ортада TensorFlow орнатылып, `data/curriculum/skill_mapping.json` файлында санатқа кіретін тақырыпқа расталған dataset skill ID көрсетілсе ғана модель қолданылуы мүмкін. Болжам белгісіз тақырыптарда ережеге ауысады. Эксперименттің нақты күйін [PROJECT_STATUS.md](PROJECT_STATUS.md) көрсетеді.

## Қауіпсіздік және деректер

Жергілікті әзірлеу серверін мектеп желісіне жариялау алдында production сервер, HTTPS, тұрақты құпия кілт, сыртқы rate-limit қоймасы және операциялық рәсімдер қажет. Нақты мектеп оқушыларын тіркеуге дейін тиісті келісімдер мен дербес деректерді қорғау талаптарын мектеппен тексеріңіз. Жою сұраулары аудит журналында тіркеледі және әкімшілік рәсім бойынша өңделеді.

SQLite сақтық көшірмесін серверді тоқтатқаннан кейін `instance/smartedu.db` файлын қорғалған қоймаға көшіру арқылы жасаңыз. Қолданбаның %PATH% мәселесін `py -0p` арқылы тексеріңіз. PowerShell кодтау мәселесінде `$env:PYTHONIOENCODING='utf-8'` орнатыңыз. Деректер қоры инициализацияланбаса, `db upgrade`, содан кейін `seed` орындаңыз. Flask портын басқа процесс алса, оның иесін тексеріңіз немесе `flask --app run run --port 5001` қолданыңыз.

### Осы жобадағы эксперименттер

Python 3.12, TensorFlow 2.18.1 және Keras 3.8.0 қолданылды. Веб-орта жоба ішіндегі `.venv` қалтасында, ML ортасы `D:/SmartEduAI-ML/.venv` ішінде. Шикі және өңделген логтар D: дискісінде сақталды. Модельдер мен графиктер жоба қалтасына жазылды. Екі пәннің әрқайсысында 1 000 оқушы және бір оқушыға 40 жарамды әрекетке дейін қамтылды.

EdNet пилоты ZIP архивінің алғашқы 16 MiB бөлігінен тексерілген 1 020 толық оқушы файлын пайдаланды. Бұл архив ретіндегі қолжетімді іріктеме. TOEIC деректерін мектептегі ағылшын тілі нәтижелеріне жалпылау үшін бөлек тексеру қажет. [Іріктеме provenance](reports/ednet_provenance.json) · [Метрикалар](reports/metrics.json)

```powershell
.\.venv-ml\Scripts\python.exe -m ml.download_datasets assistments --download
.\.venv-ml\Scripts\python.exe -m ml.download_datasets ednet --download --ednet-prefix-students 1020
foreach ($dataset in @('assistments', 'ednet')) {
    .\.venv-ml\Scripts\python.exe -m ml.preprocess $dataset --students 1000 --max-events 40
    .\.venv-ml\Scripts\python.exe -m ml.eda $dataset
    .\.venv-ml\Scripts\python.exe -m ml.train $dataset --epochs 10 --length 50 --batch 128
}
.\.venv-ml\Scripts\python.exe -m ml.verify mathematics --data data/processed/assistments.jsonl
.\.venv-ml\Scripts\python.exe -m ml.verify english --data data/processed/ednet.jsonl
```

Жергілікті әкімші тіркелгі құпиясөзін консольден өзгерте алады. Жаңа құпиясөз интерактивті түрде сұралады. Бұрынғы сессиялар жарамсыз болады.

```powershell
.\.venv\Scripts\python.exe -m flask --app run reset-password student@smartedu.test
```


## Knowledge Tracing v2

Кеңейтілген тәжірибеде түпнұсқа test жиыны сақталып, LSTM, stacked LSTM, LSTM + Attention, GRU + Attention және Transformer салыстырылады. Бастапқы модельдер `models/` ішіндегі өз орындарында сақталған. Жаңа есептер `reports/kt_v2/` ішінде. [Windows және Colab T4 арқылы қайталау нұсқаулығы](docs/kt_v2.md)


## Knowledge Tracing v3

Математика дәлдігі 72,60%, ағылшын тілі дәлдігі 65,98%. V3 модельдері бастапқы бекітілген test жиындарында бағаланды. [Есеп](reports/kt_v3_summary.json) · [Тәжірибе хаттамасы](docs/kt_v3.md) · [Colab T4](notebooks/SmartEdu_AI_Training_v3.ipynb).


## Толық датасеттермен оқыту

[SmartEdu_AI_Full_Datasets_T4.ipynb](notebooks/SmartEdu_AI_Full_Datasets_T4.ipynb) · [Colab, дереккөздер және модельді орналастыру](docs/kt_full_colab.md).
