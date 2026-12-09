# Knowledge Tracing v2 тәжірибесін қайталау

## Бекітілген бағалау тәртібі

- Бастапқы ASSISTments және EdNet JSONL файлдары SHA-256 бойынша v1 метадерегімен салыстырылады. Validation және test топтарында әр пән бойынша тиісінше 150 және 150 оқушы бар. Салыстырылатын мақсат жолдары v1 test жиынымен бірдей.
- Кеңейтілген деректерден original validation/test оқушылары толығымен алынып тасталады. Сұрақ пен дағды күрделілігінің тегістелген статистикасы модель салмағын үйретуге қатыспайтын бөлек train ішкі тобынан есептеледі.
- EdNet KT1-де уақыт сұрақтың көрсетілген сәтін білдіреді. Бір топтамадағы жауаптар кейін ғана көрінетіндіктен, v2 ресми `solving_id` мәнімен біріктіріп, сол топтаманың жауаптарын кірістен алып тастайды. Тест мақсаты мен оқушы тобы өзгермейді. Тарихтың қолжетімділігі осы себепті v1 және v2 арасында айырмашылық жасайды. [EdNet спецификациясы](https://github.com/riiid/ednet#kt1)
- ASSISTments ішіндегі `order_id` хронологиялық кілт ретінде пайдаланылады. Одан нақты секунд есептелмейді. Дереккөзде жергілікті оқу бағдарламасының topic ID-і жоқ, сондықтан оның орны белгісіз категорияға беріледі. Ағымдағы жауап пен ағымдағы тапсырманың орындалу уақыты feature vector құрамына кірмейді.
- Архитектура, checkpoint және жіктеу шегі validation жиынында таңдалады. Test бағалау барысында архитектура мен шек бекітілген. PR-AUC бағаны average precision әдісімен есептеледі.

## Windows

Бастапқы екі JSONL файлды `D:/SmartEduAI-ML/processed/` ішіндегі нұсқасымен сақтаңыз. `models/mathematics/` және `models/english/` ішіндегі v1 модельдері мен метадерегін қалдырыңыз. Бұл сеанста CPU қолданылды.

```powershell
$root = 'D:\SmartEduAI-ML'
$py = "$root\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-ml.txt
& $py -m ml.expand_kt1 "$root\raw\ednet\kt1.partial" "$root\raw\ednet\contents.zip" "$root\expanded\ednet" --students 5100
& $py -m ml.preprocess ednet --raw "$root\expanded" --output "$root\expanded\ednet.jsonl" --students 0 --max-events 60
& $py -m ml.preprocess assistments --raw "$root\raw" --output "$root\expanded\assistments.jsonl" --students 0 --max-events 60
foreach ($source in @('assistments', 'ednet')) {
    & $py -m ml.tune_kt $source --original "$root\processed\$source.jsonl" --expanded "$root\expanded\$source.jsonl" --work "$root\kt-checkpoints" --trials 6 --screen-epochs 2 --final-epochs 7 --screen-students 900 --max-train-events 22
}
```

`kt1.partial` ресми KT1 архивінің қолда бар бірінші байттары. `expand_kt1` толық файлдардан CRC-32 тексерілген архив құрады. Толық KT1 ZIP бар болса, оны `data/raw/ednet/` ішіне қойып және `--kt1-archive` арқылы беруге болады. Толық өңдеудің орнына `--students 5000`, `10000`, `20000` шектерін пайдалануға болады. `--students 0` қолда бар барлық оқушыны қамтиды. ASSISTments 2009–2010 осы шектерден аз оқушыны қамтиды.

## Colab T4

[Ноутбукті](../notebooks/SmartEdu_AI_Training.ipynb) ашып, Runtime → Change runtime type → T4 GPU таңдаңыз. Жобаны және екі бастапқы benchmark файлды Drive-қа көшіріңіз. Жаңа тәжірибеге арналған `reports/kt_v2/` қалтасын бөлек сақтаңыз. Ноутбукта кеңейтілген Optuna іздеуі мен 50 epoch шегі берілген. 100 epoch шегін қоюға болады. Жергілікті есеп пен Colab конфигурациялары бөлек нәтижелер береді.

## Веб-интеграция

Қолданба жаңа толық пакетті `reports/kt_v2/<subject>/` ішінен танып, әкімші кабинетінде сол модельдің метрикаларын көрсетеді. `models/<subject>/` ішіндегі бастапқы модельдер кері қайтуға сақталған. Flask-ты `SMARTEDU_KT_VERSION=legacy` мәнімен іске қосу бастапқы нұсқаны көрсетеді. Тақырыптың dataset skill ID сәйкестігін тексеру бөлек жүргізіледі. Сәйкестік расталмаған жағдайда сабақ, жоспар және бейімделген тест бұрынғы ережелік ұсыныстарды қолданады.

Веб-қосымшада модельді орындауға Flask пен TensorFlow бір Python ортасында болуы керек. Windows-та C: дискісінде орын шектеулі болса, ML ортасына веб тәуелділіктерін орнатыңыз да, жобаны сол интерпретатормен іске қосыңыз.

```powershell
& $py -m pip install -r requirements.txt
& $py run.py
```

[Датасеттердің көлемі, жіктелуі және SHA-256 мәндері](../reports/kt_v2/data_provenance.json). Математика бойынша Optuna-ның алғашқы есеп шығару қатесінен кейін сақталған checkpoint файлдары қайта жүктелді. Оқыту қисығына консольде сақталған төрт таңбалы эпоха журналы алынды. Validation мен test көрсеткіштері checkpoint-тегі болжамдардан қайта есептелді.
