# SmartEdu AI диаграммалары

## 1. Пайдалану жағдайлары

```mermaid
flowchart LR
    S([Оқушы]) --> T([Сабақ оқу және тест тапсыру])
    S --> P([Оқу жоспары мен есепті қарау])
    E([Мұғалім]) --> Q([Сұрақ қосу және тапсырма беру])
    E --> J([Бекітілген сынып журналын қарау])
    A([Әкімші]) --> M([Мұғалім мен сынып құру])
    A --> L([Аудит пен модель күйін қарау])
```

## 2. Деректер қоры

```mermaid
erDiagram
    USERS ||--o{ CLASSES : teaches
    USERS ||--o{ CLASS_STUDENTS : enrolls
    CLASSES ||--o{ CLASS_STUDENTS : contains
    CLASSES ||--o{ ASSIGNMENTS : receives
    CURRICULUM_SOURCES ||--o{ SUBJECTS : documents
    SUBJECTS ||--o{ GRADE_SUBJECTS : maps
    SUBJECTS ||--o{ TOPICS : groups
    TOPICS ||--o{ QUESTIONS : contains
    TOPICS ||--o{ ASSIGNMENTS : scopes
    TOPICS ||--o{ TEST_ATTEMPTS : tests
    USERS ||--o{ TEST_ATTEMPTS : starts
    TEST_ATTEMPTS ||--o{ STUDENT_ANSWERS : has
    QUESTIONS ||--o{ STUDENT_ANSWERS : answered
    USERS ||--o{ STUDY_PLAN_ITEMS : schedules
    TOPICS ||--o{ STUDY_PLAN_ITEMS : planned
    USERS ||--o{ AUDIT_LOGS : generates
```

Аудармалар `translations` кестесінде нысан түрі, идентификаторы және тіл бойынша сақталады.

## 3. Архитектура

```mermaid
flowchart LR
    Browser -->|HTML және JSON| Flask
    Flask --> Babel
    Flask --> Assessment
    Flask --> Adaptive
    Flask --> Reports
    Assessment --> SQLite
    Adaptive --> SQLite
    Adaptive --> Mapping
    Mapping -->|Расталған тақырып| LSTM
    Flask -->|PDF және XLSX| Browser
```

## 4. Деректер ағыны

```mermaid
flowchart LR
    Sources[CSV не ZIP] --> Adapters
    Adapters --> Staging[(SQLite staging)]
    Staging --> Jsonl[JSONL]
    Jsonl --> Reports[EDA және графиктер]
    Jsonl --> Train
    Train --> Artifacts[Model, metadata, history]
    Artifacts --> Inference
```

## 5. LSTM

```mermaid
flowchart TD
    Input[Өткен әрекеттер және келесі skill] --> Skills[Skill embedding]
    Input --> Response[Interaction embedding]
    Input --> Numeric[Уақыт пен missing белгісі]
    Input --> Mask[Padding mask]
    Skills --> Join[Concatenate]
    Response --> Join
    Numeric --> Join
    Join --> L1[LSTM 128]
    Mask --> L1
    L1 --> D1[Dropout 0.3]
    D1 --> L2[LSTM 64]
    Mask --> L2
    L2 --> Dense[Dense 64 ReLU]
    Dense --> D2[Dropout 0.2]
    D2 --> Out[Sigmoid]
```

## 6. Оқу әрекеті

```mermaid
flowchart TD
    Start([Кіру]) --> Catalog[Сынып пәндерін ашу]
    Catalog --> Topic[Тақырып таңдау]
    Topic --> Lesson[Сабақ оқу]
    Lesson --> Test[Тест тапсыру]
    Test --> Result[Нәтиже мен түсіндірме]
    Result --> Plan[Оқу жоспарын жаңарту]
```

## 7. Тест сұрауының реттілігі

```mermaid
sequenceDiagram
    actor S as Оқушы
    participant W as Flask
    participant A as Assessment
    participant D as SQLite
    S->>W: POST answer + CSRF
    W->>A: Иесін және енгізуді тексеру
    A->>D: Жауапты сақтау
    A->>A: Келесі бейімделген сұрақты таңдау
    A-->>W: Сақталған позиция
    W-->>S: JSON немесе қайта бағыттау
```

## 8. Диагностикалық тест

```mermaid
flowchart TD
    A[Тақырып және сұрақ саны] --> B[Жеңіл, орташа, күрделі деңгейлерді айналдыру]
    B --> C[Жауаптарды сақтау]
    C --> D[Тестті аяқтау]
    D --> E[Дұрыс, қате және жауапсыз санын шығару]
```

## 9. Бейімделген тест

```mermaid
flowchart TD
    A[Өткен жауаптар] --> B{Модель мен сәйкестік бар ма?}
    B -->|Иә| C[DKT ықтималдығы]
    B -->|Жоқ| D[Тұрақтандырылған орташа]
    C --> E[Күрделілік шегін қолдану]
    D --> E
    E --> F[Қайталанбаған жақын деңгейді таңдау]
    F --> G[Жауапты сақтау]
    G --> H{Сұрақ саны аяқталды ма?}
    H -->|Жоқ| A
    H -->|Иә| I[Нәтиже]
```

## 10. Жеке материалды құрастыру

```mermaid
flowchart LR
    A[Оқушы сыныбы мен тақырып] --> B[Ұсынылған деңгей]
    B --> C[Деңгейге сәйкес түсіндірме]
    C --> D[Мақсат, мысал және жаттығу]
    D --> E[Сабақ беті және PDF]
```

## 11. Оқу профилі

```mermaid
flowchart LR
    A[Бағаланған жауаптар] --> B[Пән, тақырып және күн бойынша топтау]
    B --> C[Дәлдік пен орташа уақыт]
    C --> D[Жеке нәтижелер және мұғалім журналы]
```

## 12. Оқыту

```mermaid
flowchart LR
    A[Тазаланған хронологиялық лог] --> B[Оқушы бойынша 70/15/15 бөлу]
    B --> C[Train encoder және scaler]
    C --> D[Терезелер және baseline]
    D --> E[LSTM және validation]
    E --> F[Test жиынындағы ортақ бағалау]
    F --> G[Кестелер, графиктер, артефакт]
```