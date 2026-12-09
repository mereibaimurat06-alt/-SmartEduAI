import os

from flask import current_app

from config import ROOT
from database import Classroom, CurriculumSource, Enrollment, GradeSubject, Question, Subject, Topic, User
from extensions import db
from services.localization import LANGUAGES, save_translation

SOURCES = {
    "plan-500": ("https://old.adilet.zan.kz/kaz/docs/V1200008170", "№ 500, 2012-11-08", 2012),
    "program-399": ("https://old.adilet.zan.kz/kaz/docs/V2200029767", "№ 399, 2022-09-16", 2022),
}


def translations(entity, key, values):
    for language, payload in zip(LANGUAGES, values, strict=True):
        save_translation(entity, key, language, payload)


def seed_catalog():
    for key, (url, version, year) in SOURCES.items():
        db.session.merge(CurriculumSource(id=key, url=url, version=version, year=year))
    db.session.flush()
    for row in (ROOT / "data/curriculum/subjects.txt").read_text(encoding="utf-8").splitlines():
        key, icon, grades, language, *names = row.split("|")
        db.session.merge(Subject(id=key, icon=icon, source_id="plan-500"))
        db.session.flush()
        first, _, last = grades.partition("-")
        for grade in range(int(first), int(last or first) + 1):
            db.session.merge(GradeSubject(subject_id=key, grade=grade, language=language, track="*"))
        translations("subject", key, ({"title": name} for name in names))
    db.session.commit()


LESSONS = [
    ("fractions", "mathematics",
     ("Жай бөлшектерді қосу", "Сложение обыкновенных дробей", "Adding fractions"),
     ("Бөлшектерді ортақ бөлімге келтіріп қосу.", "Приводить дроби к общему знаменателю и складывать их.",
      "Use a common denominator to add fractions."),
     [
         ("Бөлім бүтіннің неше тең үлеске бөлінетінін, ал алым алынған үлес санын көрсетеді. Бөлімдер тең болса, алымдарды қос: 1/5 + 2/5 = 3/5.",
          "Знаменатель показывает число равных частей целого, числитель — число взятых частей. При равных знаменателях сложите числители: 1/5 + 2/5 = 3/5.",
          "The denominator counts equal parts of a whole. The numerator counts selected parts. With the same denominator, add the numerators: 1/5 + 2/5 = 3/5."),
         ("Алдымен бөлімдердің ортақ еселігін тап. 1/3 + 1/6 есебінде 1/3 = 2/6, сондықтан қосынды 3/6 = 1/2.",
          "Найдите общее кратное знаменателей. В примере 1/3 + 1/6 замените 1/3 на 2/6. Сумма равна 3/6 = 1/2.",
          "Find a common multiple of the denominators. In 1/3 + 1/6, rewrite 1/3 as 2/6. The sum is 3/6 = 1/2."),
         ("Ең кіші ортақ еселікті пайдаланып, есепті ықшамда. 5/12 + 7/18 = 15/36 + 14/36 = 29/36.",
          "Для удобства используйте наименьшее общее кратное. 5/12 + 7/18 = 15/36 + 14/36 = 29/36.",
          "Use the least common multiple to simplify the calculation. 5/12 + 7/18 = 15/36 + 14/36 = 29/36."),
     ]),
    ("present-simple", "english",
     ("Present Simple", "Present Simple", "Present Simple"),
     ("Күнделікті әрекеттер туралы дұрыс сөйлем құрау.", "Строить предложения о повседневных действиях.",
      "Build sentences about everyday routines."),
     [
         ("Әдетті білдіру үшін Present Simple қолданылады. I read every day. He reads every day.",
          "Present Simple описывает привычки. I read every day. He reads every day.",
          "Use the present simple for habits. I read every day. He reads every day."),
         ("He, she, it есімдіктерімен етістікке -s немесе -es қосылады. Мысал: She watches birds.",
          "С he, she, it добавляется -s или -es. Пример: She watches birds.",
          "For he, she, and it, add -s or -es. Example: She watches birds."),
         ("Сұрақта does қолданылғанда негізгі етістік бастапқы қалпына келеді. Does she watch birds?",
          "После does в вопросе используется начальная форма глагола. Does she watch birds?",
          "After does, use the base form of the main verb. Does she watch birds?"),
     ]),
]

EASY = [
    ("I", "read", "reads", "books after school"), ("They", "play", "plays", "in the park"),
    ("She", "draws", "draw", "maps"), ("We", "write", "writes", "stories"),
    ("He", "drinks", "drink", "water at lunch"), ("You", "walk", "walks", "to school"),
    ("Sam", "likes", "like", "apples"), ("My friends", "make", "makes", "paper boats"),
    ("The cat", "sleeps", "sleep", "on the chair"), ("Our teacher", "speaks", "speak", "English"),
]
MEDIUM = [
    ("She", "goes", "gos", "home at four"), ("He", "watches", "watchs", "birds"),
    ("My sister", "studies", "studys", "math"), ("It", "flies", "flys", "above the trees"),
    ("Dad", "fixes", "fixs", "bikes"), ("Aruzhan", "brushes", "brushs", "her hair"),
    ("The gardener", "carries", "carrys", "water"), ("The bus", "passes", "passs", "the library"),
    ("Ali", "does", "dos", "his homework"), ("A cat", "catches", "catchs", "mice"),
]
HARD = [
    ("Does your brother", "ride", "rides", "a bike?"), ("Do they", "need", "needs", "help?"),
    ("Does the dog", "run", "runs", "every day?"), ("They do not", "sell", "sells", "toys."),
    ("She does not", "paint", "paints", "on Mondays."), ("Does the class", "begin", "begins", "at nine?"),
    ("I do not", "know", "knows", "that word."), ("Does that bird", "sing", "sings", "at night?"),
    ("The train does not", "stop", "stops", "here."), ("Do your cousins", "live", "lives", "nearby?"),
]


def add_question(topic, level, index, prompt, choices, explanation, kind="single", correct=None):
    key = f"{topic}-{level}-{index}"
    if correct is None:
        order = choices if index % 2 else list(reversed(choices))
        correct = str(order.index(choices[0]))
        choices = order
    db.session.merge(Question(id=key, topic_id=topic, difficulty=level, kind=kind,
                              correct=correct, source="SmartEdu original"))
    translations("question", key, ({"prompt": p, "options": dict(zip(map(str, range(len(choices))), choices)),
                                     "explanation": e} for p, e in zip(prompt, explanation, strict=True)))


def add_variant(topic, level, index, kind, correct, content):
    key = f"{topic}-{level}-{index}"
    db.session.merge(Question(id=key, topic_id=topic, difficulty=level, kind=kind,
                              correct=correct, source="SmartEdu original"))
    translations("question", key, content)


def seed_lessons():
    from fractions import Fraction

    for key, subject, titles, objectives, theory in LESSONS:
        db.session.merge(Topic(id=key, subject_id=subject, grade=5, term=2))
        translations("topic", key, ({"title": titles[i], "objective": objectives[i],
                                     "theory": [row[i] for row in theory]} for i in range(3)))
    db.session.flush()
    fraction_pairs = [
        [(1, 1, 4, 4), (1, 3, 5, 5), (2, 3, 7, 7), (1, 4, 8, 8), (2, 4, 9, 9),
         (3, 4, 10, 10), (5, 2, 11, 11), (7, 1, 12, 12), (4, 2, 13, 13), (6, 3, 14, 14)],
        [(1, 1, 2, 4), (1, 1, 3, 9), (1, 3, 4, 8), (2, 1, 5, 10), (3, 1, 7, 14),
         (1, 5, 3, 12), (2, 1, 5, 15), (1, 3, 6, 18), (2, 5, 3, 21), (1, 7, 4, 16)],
        [(3, 4, 8, 9), (5, 2, 6, 7), (3, 5, 10, 12), (5, 4, 14, 15), (2, 5, 9, 18),
         (4, 11, 15, 20), (7, 3, 12, 14), (9, 5, 20, 16), (7, 1, 11, 6), (6, 2, 13, 5)],
    ]
    for level, group in enumerate(fraction_pairs, 1):
        for index, (a, b, d, e) in enumerate(group, 1):
            result = Fraction(a, d) + Fraction(b, e)
            example = f"{a}/{d} + {b}/{e}"
            if level == 3:
                add_question("fractions", level, index,
                             (f"Қосындыны тап: {example}", f"Найдите сумму: {example}", f"Find the sum: {example}"),
                             [], (f"{example} = {result}",) * 3, "numeric", str(result))
            else:
                add_question("fractions", level, index, (example + " = ?",) * 3,
                             [str(result), str(result + Fraction(1, d))], (f"{example} = {result}",) * 3)
    for level, group in enumerate((EASY, MEDIUM, HARD), 1):
        for index, (prefix, good, bad, suffix) in enumerate(group, 1):
            add_question("present-simple", level, index, (f"{prefix} ___ {suffix}",) * 3,
                         [good, bad], (f"{prefix} {good} {suffix}",) * 3)
    add_variant("fractions", 1, 10, "multiple", ["a", "c"], [
        {"prompt": prompt, "options": {"a": "1/6 + 2/6", "b": "1/4 + 2/4", "c": "2/10 + 3/10"},
         "explanation": "1/6 + 2/6 = 3/6 = 1/2; 2/10 + 3/10 = 5/10 = 1/2."}
        for prompt in ("Қосындысы 1/2 болатын өрнектерді таңдаңыз.",
                       "Выберите выражения с суммой 1/2.", "Select every expression with a sum of 1/2.")
    ])
    add_variant("fractions", 2, 10, "match", {"x": "b", "y": "a", "z": "c"}, [
        {"prompt": prompt, "options": {"a": "2/3", "b": "3/4", "c": "7/10"},
         "pairs": {"x": "1/2 + 1/4", "y": "1/2 + 1/6", "z": "1/5 + 1/2"},
         "explanation": "1/2 + 1/4 = 3/4; 1/2 + 1/6 = 2/3; 1/5 + 1/2 = 7/10."}
        for prompt in ("Әр өрнекке оның қосындысын сәйкестендіріңіз.",
                       "Сопоставьте каждое выражение с его суммой.", "Match each expression to its sum.")
    ])
    add_variant("present-simple", 1, 10, "boolean", "yes", [
        {"prompt": prompt, "options": {"yes": yes, "no": no}, "explanation": explanation}
        for prompt, yes, no, explanation in [
            ("Сөйлем грамматикалық тұрғыдан дұрыс па? «Our teacher speaks English.»", "Дұрыс", "Қате",
             "Our teacher — үшінші жақтың жекеше түрі. Speak етістігіне -s қосылады."),
            ("Грамматически верно ли предложение «Our teacher speaks English.»?", "Верно", "Неверно",
             "Our teacher — третье лицо единственного числа. К speak добавляется -s."),
            ("Is this sentence grammatical? “Our teacher speaks English.”", "True", "False",
             "Our teacher is third-person singular, so speak takes -s."),
        ]
    ])
    add_variant("present-simple", 3, 10, "order", ["c", "a", "d", "b"], [
        {"prompt": prompt, "options": {"a": "your cousins", "b": "nearby?", "c": "Do", "d": "live"},
         "explanation": "Do your cousins live nearby?"}
        for prompt in ("Сөздерді сұраулы сөйлемге реттеңіз.", "Расположите слова в порядке вопроса.",
                       "Arrange the words into a question.")
    ])
    db.session.commit()


def seed_demo():
    password = os.getenv("DEMO_PASSWORD", "")
    if not current_app.config["DEVELOPMENT"] or len(password) < 10:
        raise ValueError("Set SMARTEDU_ENV=development and DEMO_PASSWORD (10+ characters).")
    users = {}
    for role, name in (("student", "Аян Сәрсен"), ("teacher", "Дана Омар"), ("admin", "SmartEdu Admin")):
        email = f"{role}@smartedu.test"
        user = db.session.scalar(db.select(User).filter_by(email=email))
        if user is None:
            user = User(email=email, name=name, role=role, grade=5 if role == "student" else None)
            user.set_password(password)
            db.session.add(user)
        users[role] = user
    db.session.flush()
    group = db.session.scalar(db.select(Classroom).filter_by(teacher_id=users["teacher"].id, name="5А"))
    if group is None:
        group = Classroom(teacher_id=users["teacher"].id, name="5А", grade=5)
        db.session.add(group)
        db.session.flush()
    db.session.merge(Enrollment(class_id=group.id, student_id=users["student"].id))
    db.session.commit()
