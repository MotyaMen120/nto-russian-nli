#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Воспроизводимое решение кейса верификации утверждений по тексту поста (NLI: supported / contradicted / not_stated).
Метрика: Macro-F1 (0..100).
Используются исключительно библиотеки из requirements.txt (numpy, pandas, scipy) без внешних API и интернета.
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import re
import time
from pathlib import Path
from itertools import combinations
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import softmax, expit

SEED = 42
LABELS = ["contradicted", "not_stated", "supported"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}


# ==============================================================================
# 1. СЛОВАРИ ЧИСЛИТЕЛЬНЫХ, МЕСЯЦЕВ, СИНОНИМОВ И МОРФОЛОГИЧЕСКИЙ СТЕММЕР
# ==============================================================================

NUM_WORDS = {
    'ноль': 0, 'нуля': 0, 'нулю': 0, 'нулевой': 0,
    'один': 1, 'одна': 1, 'одно': 1, 'одного': 1, 'одной': 1, 'одну': 1, 'одним': 1, 'одном': 1,
    'первый': 1, 'первая': 1, 'первое': 1, 'первого': 1, 'первой': 1, 'первую': 1, 'первым': 1, 'первом': 1, 'первые': 1, 'первых': 1,
    'два': 2, 'две': 2, 'двух': 2, 'двум': 2, 'двумя': 2, 'двое': 2, 'двоих': 2, 'оба': 2, 'обе': 2, 'обоих': 2, 'обеих': 2, 'пару': 2, 'пара': 2,
    'второй': 2, 'вторая': 2, 'второе': 2, 'второго': 2, 'вторую': 2, 'вторым': 2, 'втором': 2, 'вторые': 2, 'вторых': 2,
    'три': 3, 'трех': 3, 'трёх': 3, 'трем': 3, 'трём': 3, 'тремя': 3, 'трое': 3, 'троих': 3,
    'третий': 3, 'третья': 3, 'третье': 3, 'третьего': 3, 'третьей': 3, 'третью': 3, 'третьим': 3, 'третьем': 3, 'третьи': 3, 'третьих': 3,
    'четыре': 4, 'четырех': 4, 'четырёх': 4, 'четырем': 4, 'четырём': 4, 'четырьмя': 4, 'четверо': 4, 'четверых': 4,
    'четвертый': 4, 'четвёртый': 4, 'четвертая': 4, 'четвёртая': 4, 'четвертое': 4, 'четвёртое': 4, 'четвертого': 4, 'четвёртого': 4, 'четвертой': 4, 'четвёртой': 4, 'четвертую': 4, 'четвёртую': 4, 'четвертым': 4, 'четвёртым': 4, 'четвертом': 4, 'четвёртом': 4,
    'пять': 5, 'пяти': 5, 'пятью': 5, 'пятеро': 5, 'пятерых': 5,
    'пятый': 5, 'пятая': 5, 'пятое': 5, 'пятого': 5, 'пятой': 5, 'пятую': 5, 'пятым': 5, 'пятом': 5,
    'шесть': 6, 'шести': 6, 'шестью': 6, 'шестеро': 6,
    'шестой': 6, 'шестая': 6, 'шестое': 6, 'шестого': 6, 'шестую': 6, 'шестым': 6, 'шестом': 6,
    'семь': 7, 'семи': 7, 'семью': 7, 'семеро': 7,
    'седьмой': 7, 'седьмая': 7, 'седьмое': 7, 'седьмого': 7, 'седьмую': 7, 'седьмым': 7, 'седьмом': 7,
    'восемь': 8, 'восьми': 8, 'восемью': 8, 'восьмеро': 8,
    'восьмой': 8, 'восьмая': 8, 'восьмое': 8, 'восьмого': 8, 'восьмую': 8, 'восьмым': 8, 'восьмом': 8,
    'девять': 9, 'девяти': 9, 'девятью': 9,
    'девятый': 9, 'девятая': 9, 'девятое': 9, 'девятого': 9, 'девятую': 9, 'девятым': 9, 'девятом': 9,
    'десять': 10, 'десяти': 10, 'десятью': 10,
    'десятый': 10, 'десятая': 10, 'десятое': 10, 'десятого': 10, 'десятую': 10, 'десятым': 10, 'десятом': 10,
    'одиннадцать': 11, 'одиннадцати': 11, 'одиннадцатый': 11, 'одиннадцатого': 11, 'одиннадцатом': 11, 'одиннадцатой': 11, 'одиннадцатое': 11,
    'двенадцать': 12, 'двенадцати': 12, 'двенадцатый': 12, 'двенадцатого': 12, 'двенадцатом': 12, 'двенадцатой': 12, 'двенадцатое': 12,
    'тринадцать': 13, 'тринадцати': 13, 'тринадцатый': 13, 'тринадцатого': 13, 'тринадцатом': 13, 'тринадцатой': 13, 'тринадцатое': 13,
    'четырнадцать': 14, 'четырнадцати': 14, 'четырнадцатый': 14, 'четырнадцатого': 14, 'четырнадцатом': 14, 'четырнадцатой': 14, 'четырнадцатое': 14,
    'пятнадцать': 15, 'пятнадцати': 15, 'пятнадцатый': 15, 'пятнадцатого': 15, 'пятнадцатом': 15, 'пятнадцатой': 15, 'пятнадцатое': 15,
    'шестнадцать': 16, 'шестнадцати': 16, 'шестнадцатый': 16, 'шестнадцатого': 16, 'шестнадцатом': 16, 'шестнадцатой': 16, 'шестнадцатое': 16,
    'семнадцать': 17, 'семнадцати': 17, 'семнадцатый': 17, 'семнадцатого': 17, 'семнадцатом': 17, 'семнадцатой': 17, 'семнадцатое': 17,
    'восемнадцать': 18, 'восемнадцати': 18, 'восемнадцатый': 18, 'восемнадцатого': 18, 'восемнадцатом': 18, 'восемнадцатой': 18, 'восемнадцатое': 18,
    'девятнадцать': 19, 'девятнадцати': 19, 'девятнадцатый': 19, 'девятнадцатого': 19, 'девятнадцатом': 19, 'девятнадцатой': 19, 'девятнадцатое': 19,
    'двадцать': 20, 'двадцати': 20, 'двадцатый': 20, 'двадцатого': 20, 'двадцатом': 20, 'двадцатой': 20, 'двадцатое': 20,
    'тридцать': 30, 'тридцати': 30, 'тридцатый': 30, 'тридцатого': 30, 'тридцатом': 30, 'тридцатой': 30, 'тридцатое': 30,
    'сорок': 40, 'сорока': 40, 'сороковой': 40, 'сорокового': 40, 'сороковом': 40,
    'пятьдесят': 50, 'пятидесяти': 50, 'пятидесятый': 50, 'пятидесятого': 50,
    'шестьдесят': 60, 'шестидесяти': 60, 'шестидесятый': 60, 'шестидесятого': 60,
    'семьдесят': 70, 'семидесяти': 70, 'семидесятый': 70, 'семидесятого': 70,
    'восемьдесят': 80, 'восьмидесяти': 80, 'восьмидесятый': 80, 'восьмидесятого': 80,
    'девяносто': 90, 'девяноста': 90, 'девяностый': 90, 'девяностого': 90,
    'сто': 100, 'ста': 100, 'сотый': 100, 'сотого': 100, 'сотня': 100, 'сотни': 100, 'сотен': 100,
    'двести': 200, 'двухсот': 200, 'двухсотый': 200,
    'триста': 300, 'трехсот': 300, 'трёхсот': 300, 'трехсотый': 300,
    'четыреста': 400, 'четырехсот': 400, 'четырёхсот': 400,
    'пятьсот': 500, 'пятисот': 500,
    'шестьсот': 600, 'шестисот': 600,
    'семьсот': 700, 'семисот': 700,
    'восемьсот': 800, 'восьмисот': 800,
    'девятьсот': 900, 'девятисот': 900,
    'тысяча': 1000, 'тысячи': 1000, 'тысяч': 1000, 'тысячу': 1000, 'тысячей': 1000, 'тысячный': 1000, 'тысячного': 1000, 'тыс': 1000,
}

MONTH_MAP = {
    'январь': 1, 'января': 1, 'январе': 1, 'январем': 1, 'январский': 1,
    'февраль': 2, 'февраля': 2, 'феврале': 2, 'февралем': 2, 'февральский': 2,
    'март': 3, 'марта': 3, 'марте': 3, 'мартом': 3, 'мартовский': 3,
    'апрель': 4, 'апреля': 4, 'апреле': 4, 'апрелем': 4, 'апрельский': 4,
    'май': 5, 'мая': 5, 'мае': 5, 'маем': 5, 'майский': 5,
    'июнь': 6, 'июня': 6, 'июне': 6, 'июнем': 6, 'июньский': 6,
    'июль': 7, 'июля': 7, 'июле': 7, 'июлем': 7, 'июльский': 7,
    'август': 8, 'августа': 8, 'августе': 8, 'августом': 8, 'августовский': 8,
    'сентябрь': 9, 'сентября': 9, 'сентябре': 9, 'сентябрем': 9, 'сентябрьский': 9,
    'октябрь': 10, 'октября': 10, 'октябре': 10, 'октябрем': 10, 'октябрьский': 10,
    'ноябрь': 11, 'ноября': 11, 'ноябре': 11, 'ноябрем': 11, 'ноябрьский': 11,
    'декабрь': 12, 'декабря': 12, 'декабре': 12, 'декабрем': 12, 'декабрьский': 12,
}

ROMAN_MAP = {
    'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5, 'vi': 6, 'vii': 7, 'viii': 8, 'ix': 9, 'x': 10,
    'xi': 11, 'xii': 12, 'xiii': 13, 'xiv': 14, 'xv': 15, 'xvi': 16, 'xvii': 17, 'xviii': 18, 'xix': 19, 'xx': 20, 'xxi': 21
}

NUM_PREFIXES = [
    ('одно', 1), ('двух', 2), ('трех', 3), ('трёх', 3), ('четырех', 4), ('четырёх', 4),
    ('пяти', 5), ('шести', 6), ('семи', 7), ('восьми', 8), ('девяти', 9), ('десяти', 10),
    ('одиннадцати', 11), ('двенадцати', 12), ('тринадцати', 13), ('четырнадцати', 14),
    ('пятнадцати', 15), ('шестнадцати', 16), ('семнадцати', 17), ('восемнадцати', 18),
    ('девятнадцати', 19), ('двадцати', 20), ('тридцати', 30), ('сорока', 40), ('пятидесяти', 50),
    ('сто', 100), ('двухсот', 200), ('трехсот', 300), ('четырехсот', 400), ('пятисот', 500)
]

ORDINAL_STEMS = (
    'перв', 'втор', 'трет', 'четверт', 'пят', 'шест', 'седьм', 'восьм', 'девят', 'десят',
    'одиннадцат', 'двенадцат', 'тринадцат', 'четырнадцат', 'пятнадцат', 'шестнадцат',
    'семнадцат', 'восемнадцат', 'девятнадцат'
)

def is_ordinal_word(w):
    w = w.replace('ё', 'е')
    return any(
        w.startswith(st) and w not in (
            'пять', 'пяти', 'пятью', 'шесть', 'шести', 'шестью',
            'семь', 'семи', 'семью', 'восемь', 'восьми', 'восемью',
            'девять', 'девяти', 'девятью', 'десять', 'десяти', 'десятью'
        )
        for st in ORDINAL_STEMS
    )

RU_ENDINGS_V3 = sorted([
    'иями', 'ями', 'ами', 'иях', 'иям', 'ием', 'ией', 'ого', 'его', 'ому', 'ему',
    'ыми', 'ими', 'ая', 'яя', 'ое', 'ее', 'ые', 'ие', 'ой', 'ей', 'ый', 'ий', 'ую', 'юю',
    'ам', 'ям', 'ах', 'ях', 'ом', 'ем', 'ов', 'ев', 'ей', 'ии', 'ия', 'ию', 'ье', 'ья', 'ью',
    'а', 'я', 'о', 'е', 'и', 'ы', 'у', 'ю', 'ь'
], key=len, reverse=True)

RU_ENDINGS_V5 = sorted([
    'иями', 'ями', 'ами', 'иях', 'иям', 'ием', 'ией', 'ого', 'его', 'ому', 'ему',
    'ыми', 'ими', 'ых', 'их', 'ым', 'им', 'лась', 'лся', 'лись', 'лось', 'ться', 'тся',
    'ая', 'яя', 'ое', 'ее', 'ые', 'ие', 'ой', 'ей', 'ый', 'ий', 'ую', 'юю',
    'ам', 'ям', 'ах', 'ях', 'ом', 'ем', 'ов', 'ев', 'ей', 'ии', 'ия', 'ию', 'ье', 'ья', 'ью',
    'а', 'я', 'о', 'е', 'и', 'ы', 'у', 'ю', 'ь'
], key=len, reverse=True)

def ru_stem(w):
    if len(w) <= 3 or w.startswith('__') or w.startswith('⟦'):
        return w
    w = w.replace('ё', 'е')
    for end in RU_ENDINGS_V3:
        if w.endswith(end) and len(w) - len(end) >= 3:
            return w[:-len(end)]
    return w

def ru_stem_v5(w):
    if len(w) <= 3 or w.startswith('__') or w.startswith('⟦'):
        return w
    w = w.replace('ё', 'е')
    for end in RU_ENDINGS_V5:
        if w.endswith(end) and len(w) - len(end) >= 3:
            return w[:-len(end)]
    return w

STOPWORDS_V3 = {
    'и', 'в', 'во', 'на', 'с', 'со', 'по', 'к', 'ко', 'из', 'за', 'от', 'до', 'для', 'о', 'об', 'при', 'а', 'но',
    'что', 'как', 'так', 'же', 'он', 'она', 'оно', 'они', 'его', 'ее', 'её', 'их', 'этот', 'эта', 'это', 'эти',
    'этого', 'этой', 'этих', 'тот', 'та', 'то', 'те', 'того', 'той', 'тех', 'который', 'которая', 'которое',
    'которые', 'которого', 'которой', 'которых', 'свой', 'своя', 'свое', 'свои', 'своего', 'своей', 'своих',
    'быть', 'был', 'была', 'было', 'были', 'будет', 'будут', 'причем', 'причём', 'также', 'уже', 'еще', 'ещё',
    'ли', 'бы', 'у', 'или', 'ни', 'не', 'да', 'же', 'чем', 'тем', 'под', 'над', 'между', 'через', 'после', 'перед',
    'именно', 'однако', 'поэтому', 'зато', 'либо', 'тоже'
}

STOPWORDS_V5 = {
    'и', 'в', 'во', 'на', 'по', 'к', 'ко', 'из', 'за', 'от', 'для', 'о', 'об', 'при', 'а', 'но',
    'что', 'как', 'так', 'же', 'он', 'она', 'оно', 'они', 'его', 'ее', 'её', 'их', 'этот', 'эта', 'это', 'эти',
    'этого', 'этой', 'этих', 'тот', 'та', 'то', 'те', 'того', 'той', 'тех', 'который', 'которая', 'которое',
    'которые', 'которого', 'которой', 'которых', 'свой', 'своя', 'свое', 'свои', 'своего', 'своей', 'своих',
    'быть', 'был', 'была', 'было', 'были', 'будет', 'будут', 'причем', 'причём', 'также', 'уже', 'еще', 'ещё',
    'ли', 'бы', 'у', 'или', 'да', 'чем', 'тем', 'именно', 'однако', 'поэтому', 'зато', 'либо', 'тоже'
}

CLAIM_META_STEMS = {
    'ден', 'автор', 'публикац', 'объявлен', 'следующ', 'участник', 'работ', 'назначен',
    'сред', 'посетител', 'начнетс', 'встреч', 'стал', 'год', 'расположен', 'состоитс',
    'предусмотрен', 'намечен', 'доступн', 'составляет', 'площадк', 'запланирован',
    'пройдет', 'проведут', 'упомянут', 'приведен', 'опубликован', 'представлен',
    'посвящен', 'касаетс', 'охватывает', 'включает', 'используют', 'следуют',
    'организуют', 'организован', 'открыт', 'занят', 'получил', 'сообщен', 'заявлен',
    'пост', 'запис', 'текст', 'слушател', 'зрител', 'жител', 'гост', 'человек', 'люд',
    'мероприят', 'программ', 'проект', 'команд', 'групп', 'част', 'числ', 'количеств',
    'размер', 'период', 'врем', 'начал', 'конец', 'окончан', 'завершен', 'рамк', 'ход',
    'случа', 'порядк', 'правил', 'услов', 'возможност', 'качеств', 'систем', 'основ',
    'информац', 'сведен', 'данн', 'вопрос', 'ответ', 'решен', 'связ', 'причин', 'цел',
    'результат', 'итог', 'образ', 'вид', 'форм', 'тип', 'род', 'ряд', 'мест', 'зон',
    'территор', 'район', 'город', 'област', 'стран', 'мир', 'дом', 'здан', 'улиц',
    'проспект', 'площад', 'лини', 'маршрут', 'транспорт', 'движен', 'направлен',
    'стоимост', 'цен', 'рубл', 'копеек', 'копейк', 'процент', 'доля', 'уровен',
    'высокими', 'нов', 'перв', 'втор', 'трет', 'общ', 'главн', 'специальн', 'отдельн',
    'полн', 'разн', 'других', 'друг', 'сам', 'весь', 'всех', 'всем', 'кажд', 'некотор',
    'мног', 'нескольк', 'один', 'одной', 'одного', 'одн', 'любой', 'такой', 'какой',
    'сразу', 'впервые', 'снова', 'опять', 'вновь', 'ранее', 'позже', 'теперь', 'сейчас',
    'сегодн', 'завтр', 'вчер', 'наканун', 'посл', 'перед', 'около', 'порядка', 'свыш',
    'бол', 'мен', 'ровн', 'почт', 'тольк', 'лиш', 'исключительн', 'включ', 'вмест'
}

OPPOSITE_SYNS = [
    ('__syn_before__', '__syn_after__'),
    ('__syn_easier__', '__syn_harder__'),
    ('__syn_start__', '__syn_end__'),
    ('__syn_free__', '__syn_paid__'),
    ('__syn_more__', '__syn_less__'),
    ('__syn_more__', '__syn_exact__'),
]

CLAUSE_SPLIT_RE = re.compile(
    r',\s*(?:а также|а|причём|причем|при этом|и|но|однако|хотя|где|куда|откуда|когда|тогда как|поскольку|так как|чтобы|поэтому|включая|после чего|перед чем)\b|\s+—\s+'
)

SEG_SPLIT_RE_V3 = re.compile(
    r'[\n\r]+|[📌🌷🎬💥🍺✅❗️👉⚡🔥📍🗓⏰🚢🎭🎨🎼🎵🎶🏛🚌🚎🚋🚇]|[!\?]+|\.\s+(?=[А-ЯA-Z0-9«"\*])'
)

SEG_SPLIT_RE_V5 = re.compile(
    r'[\n\r]+|(?<=[\.\!\?;])\s+|[•✔️📆❄️☘🌴🩺🚈🤖⚡️👀💗💖🎀💬🚗🪙🎨🚩🦠🅿️🇷🇺🤟1️⃣2️⃣3️⃣4️⃣5️⃣6️⃣7️⃣8️⃣9️⃣0️⃣📌🌷🎬💥🍺✅❗️👉⚡🔥📍🗓⏰🚢🎭🎼🎵🎶🏛🚌🚎🚋🚇]|(?:\s+[-–—]\s+(?=\d|[А-ЯA-Z]))'
)


# ==============================================================================
# 2. ФУНКЦИИ НОРМАЛИЗАЦИИ И СЕГМЕНТАЦИИ (V3 и V5)
# ==============================================================================

def char_ngrams(words_set, n=4):
    grams = set()
    for w in words_set:
        if w.startswith('__') or w.startswith('⟦'):
            grams.add(w)
        else:
            padded = f"#{w}#"
            for i in range(max(1, len(padded) - n + 1)):
                grams.add(padded[i:i+n])
    return grams


def normalize_and_extract_v3(s, is_claim=False):
    s_low = s.lower().replace('ё', 'е')
    s_low = re.sub(r'\b(\d{1,3})\s+(\d{3})\b', r'\1\2', s_low)
    
    extra_tokens = []
    for m in re.finditer(r'\b(\d+)[,\.](\d+)\s*%', s_low):
        extra_tokens.append(f'__dec_{m.group(1)}_{m.group(2)}__')
    for m in re.finditer(r'\b(\d+),(\d+)\b', s_low):
        extra_tokens.append(f'__dec_{m.group(1)}_{m.group(2)}__')

    for m in re.finditer(r'\b([01]?\d|2[0-3]):([0-5]\d)\b', s_low):
        hr, mn = int(m.group(1)), int(m.group(2))
        extra_tokens.append(f'__time_{hr}_{mn}__')
        extra_tokens.append(f'__num_{hr}__')
    for m in re.finditer(r'\b([01]?\d|2[0-3])\.(00|15|30|45)\b', s_low):
        hr, mn = int(m.group(1)), int(m.group(2))
        extra_tokens.append(f'__time_{hr}_{mn}__')
        extra_tokens.append(f'__num_{hr}__')

    for m in re.finditer(r'\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])(?:\.(\d{4}|\d{2}))?\b', s_low):
        day, mon = int(m.group(1)), int(m.group(2))
        extra_tokens.append(f'__date_{day}_{mon}__')
        extra_tokens.append(f'__num_{day}__')
        extra_tokens.append(f'__mon_{mon}__')
        if m.group(3):
            yr = int(m.group(3))
            if yr < 100: yr += 2000
            extra_tokens.append(f'__num_{yr}__')

    raw_words = re.findall(r'⟦e:[a-z0-9]+⟧|\d+|[^\W\d_]+', s_low)
    
    stems = []
    i = 0
    n = len(raw_words)
    while i < n:
        w = raw_words[i]
        if w in NUM_WORDS or (w.isdigit() and i + 1 < n and raw_words[i+1] in ('тысяча', 'тысячи', 'тысяч', 'тыс', 'миллион', 'миллиона', 'миллионов', 'млн', 'миллиард', 'миллиарда', 'миллиардов', 'млрд')):
            val = 0
            curr = 0
            j = i
            while j < n and (raw_words[j] in NUM_WORDS or raw_words[j].isdigit() or raw_words[j] in ('миллион', 'миллиона', 'миллионов', 'млн', 'миллиард', 'миллиарда', 'миллиардов', 'млрд')):
                wj = raw_words[j]
                if wj.isdigit():
                    v = int(wj)
                elif wj in ('миллион', 'миллиона', 'миллионов', 'млн'):
                    v = 1000000
                elif wj in ('миллиард', 'миллиарда', 'миллиардов', 'млрд'):
                    v = 1000000000
                else:
                    v = NUM_WORDS[wj]
                if v >= 1000:
                    curr = (curr if curr > 0 else 1) * v
                    val += curr
                    curr = 0
                elif v >= 100 and curr > 0 and curr < 10:
                    curr *= v
                else:
                    curr += v
                j += 1
            total_val = val + curr
            stems.append(f'__num_{total_val}__')
            i = j
            continue
        if w.isdigit():
            val = int(w)
            stems.append(f'__num_{val}__')
        elif w in MONTH_MAP:
            mon = MONTH_MAP[w]
            stems.append(f'__mon_{mon}__')
        elif w in ROMAN_MAP and (i + 1 < n and raw_words[i+1][:4] in ('груп', 'век', 'вв', 'ст', 'стол', 'степ', 'глас', 'меро', 'этап', 'тур', 'мест', 'лини') or (i > 0 and raw_words[i-1][:4] in ('глас', 'груп', 'век', 'этап', 'лини'))):
            stems.append(f'__num_{ROMAN_MAP[w]}__')
        elif w in ('вдвое', 'вдвойне', 'дважды'):
            stems.append('__num_2__')
        elif w in ('втрое', 'втройне', 'трижды'):
            stems.append('__num_3__')
        elif w in ('полтора', 'полутора'):
            stems.append('__num_1_5__')
        elif w in ('полчаса', 'получаса'):
            stems.append('__num_30__')
            stems.append('минут')
        else:
            matched_pref = False
            for pref, pval in NUM_PREFIXES:
                if w.startswith(pref) and len(w) >= len(pref) + 3:
                    stems.append(f'__num_{pval}__')
                    rem = ru_stem(w[len(pref):])
                    stems.append(rem)
                    matched_pref = True
                    break
            if not matched_pref:
                if w not in STOPWORDS_V3:
                    st = ru_stem(w)
                    if st not in STOPWORDS_V3:
                        stems.append(st)
        i += 1

    stems.extend(extra_tokens)
    
    full_str = " " + " ".join(raw_words) + " "
    if any(x in full_str for x in [' завтра ', ' на следующий день ']):
        stems.append('__syn_tomorrow__')
    if any(x in full_str for x in [' сегодня ', ' в день публикации ', ' в день объявления ', ' в этот же день ', ' в тот же день ']):
        stems.append('__syn_today__')
    if any(x in full_str for x in [' вчера ', ' накануне ', ' в канун ', ' за день до ']):
        stems.append('__syn_yesterday__')
    if any(x in full_str for x in [' свыше ', ' более ', ' больше ', ' свыше чем ', ' более чем ', ' больше чем ', ' не менее ']) or '>' in s_low:
        stems.append('__syn_more__')
    if ' ровно ' in full_str:
        stems.append('__syn_exact__')
    if any(x in full_str for x in [' менее ', ' меньше ', ' не более ', ' максимум ']) or '<' in s_low:
        stems.append('__syn_less__')
    if any(x in full_str for x in [' перед ', ' до начала ', ' сначала ', ' предварительно ', ' перед этим ', ' до сеанса ', ' перед сеансом ', ' перед показом ']):
        stems.append('__syn_before__')
    if any(x in full_str for x in [' после ', ' по окончании ', ' затем ', ' потом ', ' по завершении ']):
        stems.append('__syn_after__')
    if any(x in full_str for x in [' проще ', ' упрост', ' легче ', ' облегч']):
        stems.append('__syn_easier__')
    if any(x in full_str for x in [' сложнее ', ' усложн', ' труднее ', ' ужесточ']):
        stems.append('__syn_harder__')
    if any(x in full_str for x in [' стартовал', ' начал', ' открыл', ' запуст', ' возобнов']):
        stems.append('__syn_start__')
    if any(x in full_str for x in [' завершил', ' закончил', ' закрыл', ' окончил', ' прекрат', ' отмен', ' свернул']):
        stems.append('__syn_end__')
    if any(x in full_str for x in [' бесплатн', ' свободн']):
        stems.append('__syn_free__')
    if any(x in full_str for x in [' платн', ' по билетам ', ' за плату ']):
        stems.append('__syn_paid__')
    if not is_claim and any(x in full_str for x in [' не поступал', ' не было ', ' нет ', ' без ', ' отсутств', ' ни одного ']):
        stems.append('__num_0__')

    if is_claim:
        for pat, delta in [
            (r'(?:на следующий день после|через день после)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', +1),
            (r'(?:через два дня после|спустя два дня после)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', +2),
            (r'(?:за день до|накануне)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', -1),
            (r'(?:за два дня до)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', -2),
            (r'(?:за год перед|за год до)\s+(?:[^\d,;]{0,30}?)(\d{4})\b', -1),
        ]:
            for m in re.finditer(pat, s_low):
                orig_num = int(m.group(1))
                new_num = orig_num + delta
                old_tok = f'__num_{orig_num}__'
                new_tok = f'__num_{new_num}__'
                stems = [new_tok if tok == old_tok else tok for tok in stems]
        for marker, delta in [
            ('на следующий день после', +1),
            ('через день после', +1),
            ('за день до', -1),
            ('за год перед', -1),
            ('за год до', -1),
        ]:
            if marker in s_low:
                after_part = s_low.split(marker, 1)[1]
                sub_stems = normalize_and_extract_v3(after_part, is_claim=False)[1]
                num_toks = [t for t in sub_stems if t.startswith('__num_')]
                if num_toks:
                    for nt in num_toks:
                        try:
                            v = int(nt[6:-2])
                            if (marker in ('за год перед', 'за год до') and 1800 <= v <= 2100) or (marker not in ('за год перед', 'за год до') and 1 <= v <= 31):
                                old_tok = f'__num_{v}__'
                                new_tok = f'__num_{v + delta}__'
                                stems = [new_tok if tok == old_tok else tok for tok in stems]
                        except ValueError:
                            pass
        if 'в три дня после' in s_low:
            for m in re.finditer(r'в три дня после\s+(\d{1,2})\b', s_low):
                d = int(m.group(1))
                stems.extend([f'__num_{d+1}__', f'__num_{d+2}__', f'__num_{d+3}__'])

    return set(stems), stems


def word_syn_tags_v5(w, next_w=""):
    tags = []
    if w in ('завтра',): tags.append('__syn_tomorrow__')
    elif w in ('сегодня',): tags.append('__syn_today__')
    elif w in ('вчера', 'накануне', 'канун'): tags.append('__syn_yesterday__')
    elif w in ('свыше', 'более', 'больше'): tags.append('__syn_more__')
    elif w in ('ровно',): tags.append('__syn_exact__')
    elif w in ('менее', 'меньше', 'максимум'): tags.append('__syn_less__')
    elif w in ('перед', 'сначала', 'предварительно', 'предшествовал', 'предшествовала', 'предшествовало') or w.startswith('предшеств'):
        tags.append('__syn_before__')
    elif w in ('до',) and next_w[:4] in ('нача', 'заве', 'конц', 'стар', 'откр', 'закр', 'полу', 'вече', 'утра', 'пока', 'сеан', 'ремо', 'всту', 'вмеш', 'опер', 'обуч'):
        tags.append('__syn_before__')
    elif w in ('после', 'затем', 'потом', 'позже', 'спустя') or w.startswith('следовал'):
        tags.append('__syn_after__')
    elif w in ('проще', 'легче') or w.startswith(('упрост', 'облегч')):
        tags.append('__syn_easier__')
    elif w in ('сложнее', 'труднее') or w.startswith(('усложн', 'ужесточ')):
        tags.append('__syn_harder__')
    elif w.startswith(('стартовал', 'начал', 'открыл', 'запуст', 'возобнов')):
        tags.append('__syn_start__')
    elif w.startswith(('завершил', 'закончил', 'закрыл', 'окончил', 'прекрат', 'отмен', 'свернул')):
        tags.append('__syn_end__')
    elif w.startswith(('бесплатн', 'свободн')):
        tags.append('__syn_free__')
    elif w.startswith('платн'):
        tags.append('__syn_paid__')
    elif w.startswith(('увелич', 'повыш', 'повыс', 'вырос', 'рост', 'подним', 'подня', 'расшир', 'наращ', 'подорож', 'взлет')):
        tags.append('__syn_increase__')
    elif w.startswith(('сниз', 'сниж', 'уменьш', 'сократ', 'сокращ', 'упал', 'паден', 'спад', 'суз', 'удешев')):
        tags.append('__syn_decrease__')
    elif w.startswith(('лидер', 'возглав')):
        tags.append('__syn_leader__')
        tags.append('__num_1__')
    elif w.startswith(('ближайш', 'предстоящ', 'грядущ')) or w in ('впереди', 'скоро'):
        tags.append('__syn_upcoming__')
    elif w.startswith(('минувш', 'прошл', 'прошедш')) or w in ('позади',):
        tags.append('__syn_past__')
    elif w.startswith(('поступлен', 'абитуриент', 'прием')):
        tags.append('__syn_admission__')
    elif w in ('нет', 'без', 'отсутствует', 'отсутствуют', 'нулю', 'ноль'):
        tags.append('__num_0__')
    return tags

TOKEN_RE_V5 = re.compile(
    r'⟦e:[a-z0-9]+⟧|'
    r'\b(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])(?:\.(?:\d{4}|\d{2}))?\b|'
    r'\b(?:[01]?\d|2[0-3])[:\.](?:00|05|10|15|20|25|30|35|40|45|50|55)\b|'
    r'\b\d+(?:[,\.]\d+)?\s*%|'
    r'\b\d+,\d+\b|'
    r'\b\d+\s*[кk]\b|'
    r'\d+|'
    r'[^\W\d_]+'
)

def normalize_and_extract_v5(s, is_claim=False):
    s_low = s.lower().replace('ё', 'е')
    s_low = re.sub(r'\b(\d{1,3})\s+(\d{3})\b', r'\1\2', s_low)
    
    raw_tokens = TOKEN_RE_V5.findall(s_low)
    stems = []
    i = 0
    n = len(raw_tokens)
    
    while i < n:
        w = raw_tokens[i].strip()
        next_w = raw_tokens[i+1].strip() if i + 1 < n else ""
        
        if re.match(r'^(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])(?:\.(?:\d{4}|\d{2}))?$', w):
            parts = w.split('.')
            day, mon = int(parts[0]), int(parts[1])
            stems.extend([f'__date_{day}_{mon}__', f'__num_{day}__', f'__mon_{mon}__'])
            if len(parts) == 3:
                yr = int(parts[2])
                if yr < 100: yr += 2000
                stems.append(f'__num_{yr}__')
            i += 1; continue
        if re.match(r'^(?:[01]?\d|2[0-3])[:\.](?:00|05|10|15|20|25|30|35|40|45|50|55)$', w):
            sep = ':' if ':' in w else '.'
            hr, mn = [int(x) for x in w.split(sep)]
            stems.extend([f'__time_{hr}_{mn}__', f'__num_{hr}__'])
            if mn > 0: stems.append(f'__num_{mn}__')
            i += 1; continue
        if w.endswith('%'):
            w_num = w[:-1].strip().replace('.', ',')
            if ',' in w_num:
                p1, p2 = w_num.split(',', 1)
                stems.extend([f'__pct_{p1}__', f'__dec_{p1}_{p2}__', f'__num_{p1}__'])
            else:
                stems.extend([f'__pct_{w_num}__', f'__num_{w_num}__'])
            i += 1; continue
        if ',' in w and w[0].isdigit():
            p1, p2 = w.split(',', 1)
            stems.extend([f'__dec_{p1}_{p2}__', f'__num_{p1}__'])
            i += 1; continue
        if (w.endswith('к') or w.endswith('k')) and w[:-1].strip().isdigit():
            vk = int(w[:-1].strip())
            stems.extend([f'__num_{vk}__', f'__num_{vk * 1000}__'])
            i += 1; continue
        if w.isdigit():
            val = int(w)
            if next_w in ('тысяча', 'тысячи', 'тысяч', 'тыс'):
                stems.extend([f'__num_{val * 1000}__', f'__num_{val}__'])
                i += 2; continue
            elif next_w in ('миллион', 'миллиона', 'миллионов', 'млн'):
                stems.extend([f'__num_{val * 1000000}__', f'__num_{val}__'])
                i += 2; continue
            else:
                stems.append(f'__num_{val}__')
                if next_w.startswith('процент'):
                    stems.append(f'__pct_{val}__')
                i += 1; continue
        if w in NUM_WORDS:
            val = 0; curr = 0; j = i
            while j < n and raw_tokens[j].strip() in NUM_WORDS:
                wj = raw_tokens[j].strip()
                v = NUM_WORDS[wj]
                if j > i and is_ordinal_word(raw_tokens[j-1].strip()):
                    break
                if v >= 1000:
                    curr = (curr if curr > 0 else 1) * v
                    val += curr; curr = 0
                elif v >= 100 and curr > 0 and curr < 10:
                    curr *= v
                else:
                    curr += v
                j += 1
            total_val = val + curr
            stems.append(f'__num_{total_val}__')
            if j < n and raw_tokens[j].strip().startswith('процент'):
                stems.append(f'__pct_{total_val}__')
            if total_val == 1 and j < n and raw_tokens[j].strip().startswith('мест'):
                stems.append('__syn_leader__')
            i = j; continue
        if w in MONTH_MAP:
            stems.append(f'__mon_{MONTH_MAP[w]}__')
            stems.append(ru_stem_v5(w))
            i += 1; continue
        if w in ROMAN_MAP and (next_w[:4] in ('груп', 'век', 'вв', 'ст', 'стол', 'степ', 'глас', 'меро', 'этап', 'тур', 'мест', 'лини') or (i > 0 and raw_tokens[i-1].strip()[:4] in ('глас', 'груп', 'век', 'этап', 'лини'))):
            stems.append(f'__num_{ROMAN_MAP[w]}__')
            i += 1; continue
        if w in ('вдвое', 'вдвойне', 'дважды'):
            stems.append('__num_2__'); i += 1; continue
        if w in ('втрое', 'втройне', 'трижды'):
            stems.append('__num_3__'); i += 1; continue
        if w in ('полтора', 'полутора'):
            stems.append('__num_1_5__'); i += 1; continue
        if w in ('полчаса', 'получаса'):
            stems.extend(['__num_30__', 'минут']); i += 1; continue
            
        if w == 'на' and next_w == 'следующий' and i + 2 < n and raw_tokens[i+2].strip() == 'день':
            stems.append('__syn_tomorrow__')
        if w == 'в' and next_w in ('день', 'тот', 'этот') and i + 2 < n and raw_tokens[i+2].strip() in ('публикации', 'объявления', 'же'):
            stems.append('__syn_today__')
        if w == 'за' and next_w == 'день' and i + 2 < n and raw_tokens[i+2].strip() == 'до':
            stems.append('__syn_yesterday__')
        if w == 'не' and next_w in ('менее', 'меньше'):
            stems.append('__syn_more__'); i += 2; continue
        if w == 'не' and next_w in ('более', 'больше'):
            stems.append('__syn_less__'); i += 2; continue
        if w == 'не' and next_w.startswith('поступал'):
            stems.append('__num_0__')

        stags = word_syn_tags_v5(w, next_w)
        matched_pref = False
        for pref, pval in NUM_PREFIXES:
            if w.startswith(pref) and len(w) >= len(pref) + 3:
                stems.append(f'__num_{pval}__')
                rem = ru_stem_v5(w[len(pref):])
                stems.append(rem)
                matched_pref = True
                break
        if not matched_pref:
            if w not in STOPWORDS_V5:
                st = ru_stem_v5(w)
                if st not in STOPWORDS_V5:
                    stems.append(st)
        if stags:
            stems.extend(stags)
        i += 1

    if is_claim:
        for pat, delta in [
            (r'(?:на следующий день после|через день после|со следующего дня после)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', +1),
            (r'(?:в следующем после)\s+(\d{4})\b', +1),
            (r'(?:через два дня после|спустя два дня после)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', +2),
            (r'(?:за день до|накануне)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', -1),
            (r'(?:за два дня до)\s+(?:[^\d,;]{0,30}?)(\d{1,2})\b', -2),
            (r'(?:за год перед|за год до)\s+(?:[^\d,;]{0,30}?)(\d{4})\b', -1),
        ]:
            for m in re.finditer(pat, s_low):
                orig_num = int(m.group(1))
                new_num = orig_num + delta
                old_tok = f'__num_{orig_num}__'
                new_tok = f'__num_{new_num}__'
                stems = [new_tok if tok == old_tok else tok for tok in stems]
        for marker, delta in [
            ('на следующий день после', +1),
            ('со следующего дня после', +1),
            ('через день после', +1),
            ('за день до', -1),
            ('за год перед', -1),
            ('за год до', -1),
        ]:
            if marker in s_low:
                after_part = s_low.split(marker, 1)[1]
                sub_stems = normalize_and_extract_v5(after_part, is_claim=False)[1]
                num_toks = [t for t in sub_stems if t.startswith('__num_')]
                if num_toks:
                    for nt in num_toks:
                        try:
                            v = int(nt[6:-2])
                            if (marker in ('за год перед', 'за год до') and 1800 <= v <= 2100) or (marker not in ('за год перед', 'за год до') and 1 <= v <= 31):
                                old_tok = f'__num_{v}__'
                                new_tok = f'__num_{v + delta}__'
                                stems = [new_tok if tok == old_tok else tok for tok in stems]
                        except ValueError:
                            pass
        if any(m in s_low for m in ('до конца июля', 'до конца августа', 'до конца мая', 'до конца октября', 'до конца декабря', 'до конца марта', 'до конца января')):
            for idx_t, t in enumerate(list(stems)):
                if t.startswith('__num_'):
                    v = int(t[6:-2])
                    if 1 <= v <= 30:
                        stems[idx_t] = f'__num_{31 - v}__'
                        break
        if any(m in s_low for m in ('до конца июня', 'до конца сентября', 'до конца ноября', 'до конца апреля')):
            for idx_t, t in enumerate(list(stems)):
                if t.startswith('__num_'):
                    v = int(t[6:-2])
                    if 1 <= v <= 29:
                        stems[idx_t] = f'__num_{30 - v}__'
                        break
        if 'в три дня после' in s_low:
            for m in re.finditer(r'в три дня после\s+(\d{1,2})\b', s_low):
                d = int(m.group(1))
                stems.extend([f'__num_{d+1}__', f'__num_{d+2}__', f'__num_{d+3}__'])

    return set(stems), stems


# ==============================================================================
# 3. СЕГМЕНТНОЕ ВЫРАВНИВАНИЕ, KЛАСТЕРИЗАЦИЯ СЕМЕЙСТВ И ИНЖИНИРИНГ ПРИЗНАКОВ
# ==============================================================================

def split_clauses(claim_str):
    parts = CLAUSE_SPLIT_RE.split(claim_str)
    parts = [p.strip() for p in parts if len(p.strip()) >= 5]
    if len(parts) <= 1:
        commas = [m.start() for m in re.finditer(r',', claim_str)]
        if commas:
            mid = len(claim_str) / 2.0
            best_c = min(commas, key=lambda x: abs(x - mid))
            if 10 <= best_c <= len(claim_str) - 10:
                parts = [claim_str[:best_c].strip(), claim_str[best_c+1:].strip()]
    return parts if len(parts) >= 2 else [claim_str, claim_str]


def claim_sim_v2(s1, l1, c1_str, s2, l2, c2_str):
    j_stem = len(s1 & s2) / max(1, len(s1 | s2))
    g1 = char_ngrams(s1, 4)
    g2 = char_ngrams(s2, 4)
    j_char = len(g1 & g2) / max(1, len(g1 | g2))
    return 0.65 * j_stem + 0.35 * j_char


def partition_post_claims(c_norms, claims_raw, tau2=0.40, tau3=0.40):
    n = len(claims_raw)
    if n == 1:
        return [[0]], np.zeros((1, 1))
    sim_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            sim_mat[i, j] = sim_mat[j, i] = claim_sim_v2(
                c_norms[i][0], c_norms[i][1], claims_raw[i],
                c_norms[j][0], c_norms[j][1], claims_raw[j]
            )
    if n == 2:
        return ([[0, 1]] if sim_mat[0, 1] >= tau2 else [[0], [1]]), sim_mat
    if n == 3:
        pairs = [(sim_mat[i, j], i, j) for i, j in combinations(range(3), 2)]
        pairs.sort(reverse=True)
        _, i, j = pairs[0]
        k = 3 - i - j
        if max(sim_mat[i, k], sim_mat[j, k]) >= tau3:
            return [[0, 1, 2]], sim_mat
        else:
            return [[i, j], [k]], sim_mat
    if n == 4:
        best_22_score, best_22 = -1.0, None
        for p1 in [(0,1), (0,2), (0,3)]:
            p2 = tuple(i for i in range(4) if i not in p1)
            sc = sim_mat[p1[0], p1[1]] + sim_mat[p2[0], p2[1]]
            if sc > best_22_score:
                best_22_score, best_22 = sc, [list(p1), list(p2)]
        best_31_score, best_31 = -1.0, None
        for c1 in combinations(range(4), 3):
            c2 = [i for i in range(4) if i not in c1]
            edges = sorted([sim_mat[i, j] for i, j in combinations(c1, 2)], reverse=True)
            sc = edges[0] + edges[1]
            if sc > best_31_score:
                best_31_score, best_31 = sc, [list(c1), c2]
        return (best_22 if best_22_score >= best_31_score else best_31), sim_mat
    if n == 5:
        best_score, best_part = -1.0, None
        for c1 in combinations(range(5), 3):
            c2 = [i for i in range(5) if i not in c1]
            edges = sorted([sim_mat[i, j] for i, j in combinations(c1, 2)], reverse=True)
            sc = edges[0] + edges[1] + 0.3 * edges[2] + sim_mat[c2[0], c2[1]]
            if sc > best_score:
                best_score, best_part = sc, [list(c1), c2]
        return best_part, sim_mat
    if n == 6:
        best_score, best_part = -1.0, None
        for c1 in combinations(range(6), 3):
            if 0 not in c1: continue
            c2 = [i for i in range(6) if i not in c1]
            e1 = sorted([sim_mat[i, j] for i, j in combinations(c1, 2)], reverse=True)
            e2 = sorted([sim_mat[i, j] for i, j in combinations(c2, 2)], reverse=True)
            sc = e1[0] + e1[1] + 0.3 * e1[2] + e2[0] + e2[1] + 0.3 * e2[2]
            if sc > best_score:
                best_score, best_part = sc, [list(c1), c2]
        return best_part, sim_mat
    return [[i] for i in range(n)], sim_mat


def diff_support_score_v2(diff_stems, claim_stem_list, shared_stems, t_stem_list, t_char_grams):
    if not diff_stems:
        return 0.0
    t_set = set(t_stem_list)
    exact_hits = len(diff_stems & t_set) / len(diff_stems)
    d_grams = char_ngrams(diff_stems, 4)
    gram_hits = len(d_grams & t_char_grams) / max(1, len(d_grams))
    
    c_positions = [idx for idx, w in enumerate(claim_stem_list) if w in diff_stems]
    local_neighbors = set()
    for pos in c_positions:
        for offset in [-2, -1, 1, 2]:
            npos = pos + offset
            if 0 <= npos < len(claim_stem_list):
                nw = claim_stem_list[npos]
                if nw in shared_stems and nw in t_set:
                    local_neighbors.add(nw)
                    
    t_diff_pos = [idx for idx, w in enumerate(t_stem_list) if w in diff_stems]
    if t_diff_pos and local_neighbors:
        t_neigh_pos = [idx for idx, w in enumerate(t_stem_list) if w in local_neighbors]
        min_local_dist = min(abs(p1 - p2) for p1 in t_diff_pos for p2 in t_neigh_pos)
        local_prox = 1.0 / (1.0 + 0.3 * min_local_dist)
    else:
        local_prox = 0.0

    t_shared_pos = [idx for idx, w in enumerate(t_stem_list) if w in shared_stems]
    if t_diff_pos and t_shared_pos:
        dists = sorted([abs(p1 - p2) for p1 in t_diff_pos for p2 in t_shared_pos])[:4]
        global_prox = 1.0 / (1.0 + 0.15 * np.mean(dists))
    else:
        global_prox = 0.0

    return 0.40 * exact_hits + 0.15 * gram_hits + 0.25 * local_prox + 0.20 * global_prox


def get_segs_v3(text):
    raw_segs = SEG_SPLIT_RE_V3.split(text)
    segs = []
    for s in raw_segs:
        s = s.strip()
        if len(s) >= 3:
            st_set, st_list = normalize_and_extract_v3(s, is_claim=False)
            if st_set:
                segs.append((st_set, st_list, char_ngrams(st_set, 4)))
    if not segs:
        st_set, st_list = normalize_and_extract_v3(text, is_claim=False)
        segs.append((st_set, st_list, char_ngrams(st_set, 4)))
    return segs


def segment_diff_support(diff_stems, claim_stem_list, shared_stems, t_segs, t_stem_list, t_char_grams):
    if not diff_stems:
        return 0.0, 0.0, 0.0
    base_sc = diff_support_score_v2(diff_stems, claim_stem_list, shared_stems, t_stem_list, t_char_grams)
    
    best_seg_score = -1.0
    best_seg_diff_hit = 0.0
    best_seg_gram_hit = 0.0
    d_grams = char_ngrams(diff_stems, 4)
    
    c_positions = [idx for idx, w in enumerate(claim_stem_list) if w in diff_stems]
    local_neighbors = set()
    for pos in c_positions:
        for offset in [-3, -2, -1, 1, 2, 3]:
            npos = pos + offset
            if 0 <= npos < len(claim_stem_list):
                nw = claim_stem_list[npos]
                if nw in shared_stems:
                    local_neighbors.add(nw)
                    
    weighted_seg_hit = 0.0
    total_seg_weight = 0.0
    
    for s_set, s_list, s_grams in t_segs:
        ov_shared = len(s_set & shared_stems)
        ov_neigh = len(s_set & local_neighbors)
        dh = len(diff_stems & s_set) / len(diff_stems)
        gh = len(d_grams & s_grams) / max(1, len(d_grams))
        if ov_shared > 0:
            w_seg = (ov_shared + 2.5 * ov_neigh) ** 2
            weighted_seg_hit += w_seg * (0.75 * dh + 0.25 * gh)
            total_seg_weight += w_seg
            
        sh_score = ov_shared + 2.0 * ov_neigh
        if sh_score > best_seg_score or (sh_score == best_seg_score and dh > best_seg_diff_hit):
            best_seg_score = sh_score
            best_seg_diff_hit = dh
            best_seg_gram_hit = gh
            
    w_avg_hit = weighted_seg_hit / total_seg_weight if total_seg_weight > 0 else 0.0
    best_seg_combined = 0.75 * best_seg_diff_hit + 0.25 * best_seg_gram_hit
    return base_sc, best_seg_combined, w_avg_hit


def get_edit_span_and_context(u_list, v_list):
    len_u, len_v = len(u_list), len(v_list)
    p = 0
    while p < len_u and p < len_v and u_list[p] == v_list[p]:
        p += 1
    s = 0
    while s < (len_u - p) and s < (len_v - p) and u_list[len_u - 1 - s] == v_list[len_v - 1 - s]:
        s += 1
    edit_u = set(u_list[p : len_u - s])
    edit_v = set(v_list[p : len_v - s])
    if len(edit_u) > 5 or len(edit_v) > 5:
        su, sv = set(u_list), set(v_list)
        edit_u = su - sv
        edit_v = sv - su
        u_pos = [idx for idx, w in enumerate(u_list) if w in edit_u]
        ctx = set()
        for pos in u_pos:
            for off in [-3, -2, -1, 1, 2, 3]:
                if 0 <= pos + off < len_u and u_list[pos + off] in (su & sv):
                    ctx.add(u_list[pos + off])
        return edit_u, edit_v, ctx
    else:
        left_ctx = u_list[max(0, p - 3) : p]
        right_ctx = u_list[len_u - s : min(len_u, len_u - s + 3)]
        return edit_u, edit_v, set(left_ctx + right_ctx)


def get_segs_v5(text):
    raw_segs = SEG_SPLIT_RE_V5.split(text)
    segs = []
    for s in raw_segs:
        s = s.strip()
        if len(s) >= 2:
            st_set, st_list = normalize_and_extract_v5(s, is_claim=False)
            if st_set:
                segs.append((st_set, st_list, char_ngrams(st_set, 4)))
    if not segs:
        st_set, st_list = normalize_and_extract_v5(text, is_claim=False)
        segs.append((st_set, st_list, char_ngrams(st_set, 4)))
    return segs


def score_edit_span_v5(edit_stems, local_ctx, shared_stems, t_segs, t_stem_list, t_char_grams, seg_idf):
    if not edit_stems:
        return 0.0, 0.0, 0.0
    t_set = set(t_stem_list)
    exact_hits = len(edit_stems & t_set) / len(edit_stems)
    d_grams = char_ngrams(edit_stems, 4)
    gram_hits = len(d_grams & t_char_grams) / max(1, len(d_grams))
    
    t_edit_pos = [idx for idx, w in enumerate(t_stem_list) if w in edit_stems]
    if not t_edit_pos:
        e_prefs = {w[:4] for w in edit_stems if len(w) >= 4 and not w.startswith('__')}
        if e_prefs:
            t_edit_pos = [idx for idx, w in enumerate(t_stem_list) if len(w) >= 4 and not w.startswith('__') and w[:4] in e_prefs]
            
    if t_edit_pos and local_ctx:
        best_pos_prox = 0.0
        for p1 in t_edit_pos:
            prox_sum = 0.0
            for p2 in range(max(0, p1 - 10), min(len(t_stem_list), p1 + 11)):
                if p1 == p2: continue
                w2 = t_stem_list[p2]
                if w2 in local_ctx:
                    dist = abs(p1 - p2)
                    prox_sum += seg_idf.get(w2, 1.0) * (1.0 / (1.0 + 0.35 * dist))
                elif w2 in shared_stems:
                    dist = abs(p1 - p2)
                    prox_sum += 0.35 * seg_idf.get(w2, 1.0) * (1.0 / (1.0 + 0.35 * dist))
            if prox_sum > best_pos_prox:
                best_pos_prox = prox_sum
        local_prox = min(1.5, best_pos_prox / max(1.0, sum(seg_idf.get(w, 1.0) for w in (local_ctx & t_set))))
    else:
        local_prox = 0.0
        
    best_seg_sc = -1.0
    best_seg_hit = 0.0
    w_seg_num = 0.0
    w_seg_den = 0.0
    
    for s_set, s_list, s_grams in t_segs:
        sh_idf = sum(seg_idf.get(w, 1.0) for w in (s_set & shared_stems))
        ctx_idf = sum(seg_idf.get(w, 1.0) for w in (s_set & local_ctx))
        dh = len(edit_stems & s_set) / len(edit_stems)
        gh = len(d_grams & s_grams) / max(1, len(d_grams))
        comb_dh = 0.75 * dh + 0.25 * gh
        if sh_idf + ctx_idf > 0:
            wt = (sh_idf + 2.5 * ctx_idf) ** 2
            w_seg_num += wt * comb_dh
            w_seg_den += wt
        align_sc = sh_idf + 2.5 * ctx_idf
        if align_sc > best_seg_sc or (abs(align_sc - best_seg_sc) < 1e-6 and comb_dh > best_seg_hit):
            best_seg_sc = align_sc
            best_seg_hit = comb_dh
            
    w_seg_avg = w_seg_num / w_seg_den if w_seg_den > 0 else 0.0
    base_sc = 0.40 * exact_hits + 0.15 * gram_hits + 0.45 * local_prox
    return base_sc, best_seg_hit, w_seg_avg


def extract_all_features(df):
    """Извлекает 93 базовых признака v3 + 16 дополнительных признаков v5 + текстовые представления."""
    n_rows = len(df)
    post_groups = []
    df_indexed = df.copy()
    df_indexed["__row_idx__"] = np.arange(n_rows)
    
    row_features_v3 = [None] * n_rows
    addon_v5 = np.zeros((n_rows, 16), dtype=np.float64)
    unmatched_texts = [""] * n_rows
    diff_texts = [""] * n_rows
    claim_norm_texts = [""] * n_rows
    
    for text, grp in df_indexed.groupby("text", sort=False):
        idxs = grp["__row_idx__"].tolist()
        claims_raw = grp["claim"].tolist()
        n = len(claims_raw)
        
        # V3 structures
        t_stems, t_list = normalize_and_extract_v3(text, is_claim=False)
        t_char4 = char_ngrams(t_stems, 4)
        t_char5 = char_ngrams(t_stems, 5)
        t_segs = get_segs_v3(text)
        t_raw_words = set(re.findall(r'\w+|⟦e:[a-z0-9]+⟧', text.lower().replace('ё', 'е')))
        
        t_pref4 = {w[:4] for w in t_stems if len(w) >= 4 and not w.startswith('__')}
        t_pref5 = {w[:5] for w in t_stems if len(w) >= 5 and not w.startswith('__')}
        
        t_bigrams = set()
        for a in range(len(t_list)):
            for b in range(a+1, min(len(t_list), a+4)):
                t_bigrams.add((t_list[a], t_list[b]))
                t_bigrams.add((t_list[b], t_list[a]))
                
        c_norms = [normalize_and_extract_v3(c, is_claim=True) for c in claims_raw]
        clusters, sim_mat = partition_post_claims(c_norms, claims_raw)
        
        # V5 structures
        t_stems_v5, t_list_v5 = normalize_and_extract_v5(text, is_claim=False)
        t_char4_v5 = char_ngrams(t_stems_v5, 4)
        t_segs_v5 = get_segs_v5(text)
        seg_df_v5 = Counter()
        for s_set, _, _ in t_segs_v5:
            for w in s_set:
                seg_df_v5[w] += 1
        n_segs_v5 = len(t_segs_v5)
        seg_idf_v5 = {w: 1.0 + np.log((1.0 + n_segs_v5) / (1.0 + df_c)) for w, df_c in seg_df_v5.items()}
        c_data_v5 = [normalize_and_extract_v5(c, is_claim=True) for c in claims_raw]
        
        indiv = []
        for i in range(n):
            c_str = claims_raw[i]
            c_stems, c_list = c_norms[i]
            c_content = {w for w in c_stems if w not in CLAIM_META_STEMS and not w.startswith('__syn_')}
            if not c_content:
                c_content = c_stems
                
            c_raw_words = set(re.findall(r'\w+|⟦e:[a-z0-9]+⟧', c_str.lower().replace('ё', 'е')))
            c_char4 = char_ngrams(c_stems, 4)
            c_char5 = char_ngrams(c_stems, 5)
            c_cont_char4 = char_ngrams(c_content, 4)
            
            stem_cov = len(c_stems & t_stems) / max(1, len(c_stems))
            stem_unm = len(c_stems - t_stems)
            cont_cov = len(c_content & t_stems) / max(1, len(c_content))
            cont_unm = len(c_content - t_stems)
            cont_c4_cov = len(c_cont_char4 & t_char4) / max(1, len(c_cont_char4))
            
            unm_cont = {w for w in (c_content - t_stems) if not w.startswith(('__', '⟦'))}
            pref4_hits = sum(1 for w in unm_cont if len(w) >= 4 and w[:4] in t_pref4)
            truly_unm_cont = len(c_content - t_stems) - pref4_hits
            
            raw_cov = len(c_raw_words & t_raw_words) / max(1, len(c_raw_words))
            raw_unm = len(c_raw_words - t_raw_words)
            char4_cov = len(c_char4 & t_char4) / max(1, len(c_char4))
            char4_unm = len(c_char4 - t_char4)
            char5_cov = len(c_char5 & t_char5) / max(1, len(c_char5))
            
            c_bigrams = [(c_list[a], c_list[a+1]) for a in range(max(0, len(c_list)-1))]
            bg_cov = sum(1 for bg in c_bigrams if bg in t_bigrams) / max(1, len(c_bigrams)) if c_bigrams else 1.0
            
            c_nums = {w for w in c_stems if w.startswith(('__num_', '__time_', '__date_', '__dec_', '__mon_'))}
            num_cnt = len(c_nums)
            num_cov = len(c_nums & t_stems) / max(1, num_cnt) if num_cnt > 0 else 1.0
            num_unm = len(c_nums - t_stems)
            
            c_ents = {w for w in c_stems if w.startswith('⟦e:')}
            ent_cnt = len(c_ents)
            ent_unm = len(c_ents - t_stems)
            
            syn_conflict = 0
            for s_a, s_b in OPPOSITE_SYNS:
                if (s_a in c_stems and s_a not in t_stems and s_b in t_stems) or \
                   (s_b in c_stems and s_b not in t_stems and s_a in t_stems):
                    syn_conflict += 1
                    
            c_low = " " + c_str.lower().replace('ё', 'е') + " "
            t_low = " " + text.lower().replace('ё', 'е') + " "
            exact_quant = 1.0 if (any(q in c_low for q in [' ровно ', ' только ', ' исключительно ', ' лишь ']) and not any(q in t_low for q in [' ровно ', ' только ', ' исключительно ', ' лишь '])) else 0.0
            c_neg = 1.0 if (' не ' in c_low or ' без ' in c_low or ' нет ' in c_low) else 0.0
            
            clauses = split_clauses(c_str)
            cl_covs, cl_unms, cl_c4_covs = [], [], []
            cl_cont_covs, cl_cont_unms = [], []
            for cl_str in clauses:
                cl_st, _ = normalize_and_extract_v3(cl_str, is_claim=True)
                cl_ct = {w for w in cl_st if w not in CLAIM_META_STEMS and not w.startswith('__syn_')}
                if not cl_st:
                    cl_covs.append(1.0); cl_unms.append(0); cl_c4_covs.append(1.0)
                else:
                    cl_covs.append(len(cl_st & t_stems) / len(cl_st))
                    cl_unms.append(len(cl_st - t_stems))
                    cl_c4 = char_ngrams(cl_st, 4)
                    cl_c4_covs.append(len(cl_c4 & t_char4) / max(1, len(cl_c4)))
                if not cl_ct:
                    cl_cont_covs.append(1.0); cl_cont_unms.append(0)
                else:
                    unm_cl = {w for w in (cl_ct - t_stems) if not (len(w) >= 4 and not w.startswith('__') and w[:4] in t_pref4)}
                    cl_cont_covs.append(1.0 - len(unm_cl) / len(cl_ct))
                    cl_cont_unms.append(len(unm_cl))
                    
            cl_min_cov, cl_max_cov = min(cl_covs), max(cl_covs)
            cl_diff_cov = cl_max_cov - cl_min_cov
            cl_max_unm, cl_min_unm = max(cl_unms), min(cl_unms)
            cl_min_c4 = min(cl_c4_covs)
            cl_cont_min_cov = min(cl_cont_covs)
            cl_cont_max_unm = max(cl_cont_unms)
            
            seg_cov = max(len(s_set & c_stems) / max(1, len(c_stems)) for s_set, _, _ in t_segs)
            if len(t_list) <= 20:
                win20_cov = stem_cov
            else:
                win20_cov = max(len(set(t_list[s:s+20]) & c_stems) / max(1, len(c_stems)) for s in range(0, len(t_list)-10, 4))
                
            unmatched_texts[idxs[i]] = " ".join(sorted(c_stems - t_stems))
            claim_norm_texts[idxs[i]] = " ".join(c_list)
            
            indiv.append({
                "stem_cov": stem_cov, "stem_unm": stem_unm,
                "cont_cov": cont_cov, "cont_unm": cont_unm, "cont_c4_cov": cont_c4_cov, "truly_unm_cont": truly_unm_cont,
                "raw_cov": raw_cov, "raw_unm": raw_unm,
                "char4_cov": char4_cov, "char4_unm": char4_unm, "char5_cov": char5_cov,
                "bg_cov": bg_cov,
                "num_cnt": num_cnt, "num_cov": num_cov, "num_unm": num_unm,
                "ent_cnt": ent_cnt, "ent_unm": ent_unm,
                "syn_conflict": syn_conflict, "exact_quant": exact_quant, "c_neg": c_neg,
                "cl_min_cov": cl_min_cov, "cl_max_cov": cl_max_cov, "cl_diff_cov": cl_diff_cov,
                "cl_max_unm": cl_max_unm, "cl_min_unm": cl_min_unm, "cl_min_c4": cl_min_c4,
                "cl_cont_min_cov": cl_cont_min_cov, "cl_cont_max_unm": cl_cont_max_unm,
                "win20_cov": win20_cov, "seg_cov": seg_cov,
                "len_stems": len(c_stems), "ratio_len": len(c_stems) / max(1, len(t_stems))
            })
            
        post_stem_cov_mean = np.mean([d["stem_cov"] for d in indiv])
        post_cont_cov_mean = np.mean([d["cont_cov"] for d in indiv])
        post_stem_unm_mean = np.mean([d["stem_unm"] for d in indiv])
        post_cl_min_cov_mean = np.mean([d["cl_min_cov"] for d in indiv])
        
        for cl in clusters:
            k = len(cl)
            triplet_best_pair = None
            triplet_third = None
            if k == 3:
                p_list = [(sim_mat[u, v], u, v) for u, v in combinations(cl, 2)]
                p_list.sort(reverse=True)
                _, u_best, v_best = p_list[0]
                triplet_best_pair = {u_best, v_best}
                triplet_third = [x for x in cl if x not in triplet_best_pair][0]
                
            fam_max_sims, fam_mean_sims = {}, {}
            fam_uniq_cnts, fam_uniq_unm_cnts, fam_uniq_mat_cnts = {}, {}, {}
            
            for i in cl:
                other_members = [j for j in cl if j != i]
                if not other_members:
                    fam_max_sims[i] = 0.0; fam_mean_sims[i] = 0.0
                    fam_uniq_cnts[i] = 0; fam_uniq_unm_cnts[i] = 0; fam_uniq_mat_cnts[i] = 0
                else:
                    sims_i = [sim_mat[i, j] for j in other_members]
                    fam_max_sims[i] = max(sims_i)
                    fam_mean_sims[i] = np.mean(sims_i)
                    union_others = set()
                    for j in other_members:
                        union_others |= c_norms[j][0]
                    uniq_i = c_norms[i][0] - union_others
                    fam_uniq_cnts[i] = len(uniq_i)
                    fam_uniq_unm_cnts[i] = len(uniq_i - t_stems)
                    fam_uniq_mat_cnts[i] = len(uniq_i & t_stems)
                    
            for i in cl:
                r_i = idxs[i]
                d = indiv[i]
                other_members = [j for j in cl if j != i]
                
                # V3 pairwise differential
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    si, li = c_norms[i]
                    sj, lj = c_norms[j_star]
                    diff_i = si - sj
                    diff_j = sj - si
                    shared_ij = si & sj
                    
                    diff_texts[r_i] = " ".join(sorted(diff_i))
                    
                    diff_i_len, diff_j_len = len(diff_i), len(diff_j)
                    sup_i, seg_sup_i, wseg_sup_i = segment_diff_support(diff_i, li, shared_ij, t_segs, t_list, t_char4)
                    sup_j, seg_sup_j, wseg_sup_j = segment_diff_support(diff_j, lj, shared_ij, t_segs, t_list, t_char4)
                    
                    ex_i = len(diff_i & t_stems) / max(1, len(diff_i)) if diff_i else 0.5
                    ex_j = len(diff_j & t_stems) / max(1, len(diff_j)) if diff_j else 0.5
                    unm_diff_i, unm_diff_j = len(diff_i - t_stems), len(diff_j - t_stems)
                    
                    p4_i = sum(1 for w in diff_i if (w in t_stems) or (len(w)>=4 and not w.startswith('__') and w[:4] in t_pref4)) / max(1, len(diff_i)) if diff_i else 0.5
                    p4_j = sum(1 for w in diff_j if (w in t_stems) or (len(w)>=4 and not w.startswith('__') and w[:4] in t_pref4)) / max(1, len(diff_j)) if diff_j else 0.5
                    
                    num_di = {w for w in diff_i if w.startswith(('__num_', '__time_', '__date_', '__dec_', '__mon_'))}
                    num_dj = {w for w in diff_j if w.startswith(('__num_', '__time_', '__date_', '__dec_', '__mon_'))}
                    num_sup_i = len(num_di & t_stems) / len(num_di) if num_di else 0.5
                    num_sup_j = len(num_dj & t_stems) / len(num_dj) if num_dj else 0.5
                    
                    sib3_ov_i, sib3_ov_j = 0.0, 0.0
                    if k == 3 and i in triplet_best_pair and triplet_third is not None:
                        sw = c_norms[triplet_third][0]
                        sib3_ov_i = len(diff_i & sw) / max(1, len(diff_i)) if diff_i else 0.0
                        sib3_ov_j = len(diff_j & sw) / max(1, len(diff_j)) if diff_j else 0.0
                        
                    # V5 edit-span differential
                    si5, li5 = c_data_v5[i]
                    sj5, lj5 = c_data_v5[j_star]
                    edit_i, edit_j, local_ctx = get_edit_span_and_context(li5, lj5)
                    shared_ij5 = si5 & sj5
                    b5_i, seg5_i, w5_i = score_edit_span_v5(edit_i, local_ctx, shared_ij5, t_segs_v5, t_list_v5, t_char4_v5, seg_idf_v5)
                    b5_j, seg5_j, w5_j = score_edit_span_v5(edit_j, local_ctx, shared_ij5, t_segs_v5, t_list_v5, t_char4_v5, seg_idf_v5)
                    ex5_i = len(edit_i & t_stems_v5) / max(1, len(edit_i)) if edit_i else 0.5
                    ex5_j = len(edit_j & t_stems_v5) / max(1, len(edit_j)) if edit_j else 0.5
                    sib3_5i, sib3_5j = 0.0, 0.0
                    if k == 3 and i in triplet_best_pair and triplet_third is not None:
                        sw5 = c_data_v5[triplet_third][0]
                        sib3_5i = len(edit_i & sw5) / max(1, len(edit_i)) if edit_i else 0.0
                        sib3_5j = len(edit_j & sw5) / max(1, len(edit_j)) if edit_j else 0.0
                    comb5_i = 0.45 * b5_i + 0.25 * seg5_i + 0.30 * w5_i + 0.35 * sib3_5i
                    comb5_j = 0.45 * b5_j + 0.25 * seg5_j + 0.30 * w5_j + 0.35 * sib3_5j
                else:
                    diff_i_len = diff_j_len = 0
                    sup_i = seg_sup_i = wseg_sup_i = sup_j = seg_sup_j = wseg_sup_j = 0.0
                    ex_i = ex_j = p4_i = p4_j = 0.0
                    unm_diff_i = unm_diff_j = 0
                    num_sup_i = num_sup_j = sib3_ov_i = sib3_ov_j = 0.0
                    b5_i = b5_j = seg5_i = seg5_j = w5_i = w5_j = ex5_i = ex5_j = comb5_i = comb5_j = 0.0
                    
                si5_own = c_data_v5[i][0]
                stem_cov_v5 = len(si5_own & t_stems_v5) / max(1, len(si5_own))
                stem_unm_v5 = len(si5_own - t_stems_v5)
                addon_v5[r_i] = [
                    stem_cov_v5, float(stem_unm_v5),
                    b5_i, b5_j, b5_i - b5_j,
                    seg5_i, seg5_j, seg5_i - seg5_j,
                    w5_i, w5_j, w5_i - w5_j,
                    ex5_i, ex5_j, ex5_i - ex5_j,
                    comb5_i, comb5_i - comb5_j
                ]
                
                is_triplet_pair = 1.0 if (k == 3 and i in triplet_best_pair) else 0.0
                is_triplet_third = 1.0 if (k == 3 and i == triplet_third) else 0.0
                
                f_stem_cov_mean = np.mean([indiv[x]["stem_cov"] for x in cl])
                f_cont_cov_mean = np.mean([indiv[x]["cont_cov"] for x in cl])
                f_cl_min_cov_mean = np.mean([indiv[x]["cl_min_cov"] for x in cl])
                f_unm_mean = np.mean([indiv[x]["stem_unm"] for x in cl])
                f_truly_unm_mean = np.mean([indiv[x]["truly_unm_cont"] for x in cl])
                
                f_max_sim_mean = np.mean([fam_max_sims[x] for x in cl])
                f_mean_sim_mean = np.mean([fam_mean_sims[x] for x in cl])
                f_uniq_mean = np.mean([fam_uniq_cnts[x] for x in cl])
                
                is_min_uniq_in_fam = 1.0 if (k >= 2 and fam_uniq_cnts[i] == min(fam_uniq_cnts.values())) else 0.0
                is_max_uniq_in_fam = 1.0 if (k >= 2 and fam_uniq_cnts[i] == max(fam_uniq_cnts.values()) and fam_uniq_cnts[i] > min(fam_uniq_cnts.values())) else 0.0
                is_max_meansim_in_fam = 1.0 if (k == 3 and fam_mean_sims[i] == max(fam_mean_sims.values())) else 0.0
                is_min_maxsim_in_fam = 1.0 if (k == 3 and fam_max_sims[i] == min(fam_max_sims.values())) else 0.0
                
                comb_i = 0.45 * sup_i + 0.25 * seg_sup_i + 0.30 * wseg_sup_i + 0.35 * sib3_ov_i
                comb_j = 0.45 * sup_j + 0.25 * seg_sup_j + 0.30 * wseg_sup_j + 0.35 * sib3_ov_j
                
                row_features_v3[r_i] = [
                    d["stem_cov"], d["stem_unm"],
                    d["cont_cov"], d["cont_unm"], d["cont_c4_cov"], d["truly_unm_cont"],
                    d["raw_cov"], d["raw_unm"],
                    d["char4_cov"], d["char4_unm"], d["char5_cov"], d["bg_cov"],
                    d["num_cnt"], d["num_cov"], d["num_unm"],
                    d["ent_cnt"], d["ent_unm"],
                    d["syn_conflict"], d["exact_quant"], d["c_neg"],
                    d["cl_min_cov"], d["cl_max_cov"], d["cl_diff_cov"],
                    d["cl_max_unm"], d["cl_min_unm"], d["cl_min_c4"],
                    d["cl_cont_min_cov"], d["cl_cont_max_unm"],
                    d["win20_cov"], d["seg_cov"], d["len_stems"], d["ratio_len"],
                    
                    float(n),
                    1.0 if n == 1 else 0.0, 1.0 if n == 2 else 0.0, 1.0 if n == 3 else 0.0,
                    1.0 if n == 4 else 0.0, 1.0 if n == 5 else 0.0, 1.0 if n == 6 else 0.0,
                    float(k),
                    1.0 if k == 1 else 0.0, 1.0 if k == 2 else 0.0, 1.0 if k == 3 else 0.0,
                    
                    fam_max_sims[i], fam_mean_sims[i],
                    fam_max_sims[i] - f_max_sim_mean, fam_mean_sims[i] - f_mean_sim_mean,
                    float(fam_uniq_cnts[i]), float(fam_uniq_unm_cnts[i]), float(fam_uniq_mat_cnts[i]),
                    fam_uniq_cnts[i] - f_uniq_mean,
                    is_triplet_pair, is_triplet_third,
                    is_min_uniq_in_fam, is_max_uniq_in_fam,
                    is_max_meansim_in_fam, is_min_maxsim_in_fam,
                    1.0 if (k == 2 and max(diff_i_len, diff_j_len) <= 3) else 0.0,
                    1.0 if (k == 2 and max(diff_i_len, diff_j_len) >= 4) else 0.0,
                    
                    float(diff_i_len), float(diff_j_len),
                    float(diff_i_len - diff_j_len), float(max(diff_i_len, diff_j_len)),
                    sup_i, sup_j, sup_i - sup_j,
                    seg_sup_i, seg_sup_j, seg_sup_i - seg_sup_j,
                    wseg_sup_i, wseg_sup_j, wseg_sup_i - wseg_sup_j,
                    ex_i, ex_j, ex_i - ex_j,
                    p4_i, p4_j, p4_i - p4_j,
                    float(unm_diff_i), float(unm_diff_j), float(unm_diff_i - unm_diff_j),
                    num_sup_i - num_sup_j,
                    sib3_ov_i - sib3_ov_j,
                    comb_i - comb_j,
                    
                    d["stem_cov"] - post_stem_cov_mean,
                    d["cont_cov"] - post_cont_cov_mean,
                    d["stem_unm"] - post_stem_unm_mean,
                    d["cl_min_cov"] - post_cl_min_cov_mean,
                    d["stem_cov"] - f_stem_cov_mean,
                    d["cont_cov"] - f_cont_cov_mean,
                    d["cl_min_cov"] - f_cl_min_cov_mean,
                    d["stem_unm"] - f_unm_mean,
                    d["truly_unm_cont"] - f_truly_unm_mean,
                ]
                
        post_groups.append((idxs, clusters, sim_mat))
        
    return np.array(row_features_v3, dtype=np.float64), addon_v5, post_groups, unmatched_texts, diff_texts, claim_norm_texts


# ==============================================================================
# 4. МОДЕЛИ: TF-IDF, LOGREG, MLP (SiLU), ПАРНЫЙ КЛАССИФИКАТОР, МЕТА-СТЭКИНГ И ДЕКОДЕР
# ==============================================================================

class FastTfidfVectorizer:
    def __init__(self, mode='char_wb', ngram_range=(2, 4), min_df=2, max_features=25000, sublinear_tf=True):
        self.mode = mode
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.vocab_ = {}
        self.idf_ = None
        
    def _extract_ngrams(self, text):
        text = text.lower().replace('ё', 'е')
        min_n, max_n = self.ngram_range
        grams = []
        if self.mode == 'char_wb':
            words = re.findall(r'⟦e:[a-z0-9]+⟧|\w+', text)
            for w in words:
                if w.startswith('⟦e:'):
                    grams.append('⟦e⟧')
                    continue
                pw = f" {w} "
                lw = len(pw)
                for n in range(min_n, max_n + 1):
                    for i in range(lw - n + 1):
                        grams.append(pw[i:i+n])
        else:
            words = text.split()
            lw = len(words)
            for n in range(min_n, max_n + 1):
                for i in range(lw - n + 1):
                    grams.append(" ".join(words[i:i+n]))
        return Counter(grams)
        
    def fit(self, texts):
        df_counts = Counter()
        for t in texts:
            c = self._extract_ngrams(t)
            for g in c.keys():
                df_counts[g] += 1
        valid = [(cnt, g) for g, cnt in df_counts.items() if cnt >= self.min_df]
        valid.sort(reverse=True)
        if self.max_features and len(valid) > self.max_features:
            valid = valid[:self.max_features]
        self.vocab_ = {g: idx for idx, (_, g) in enumerate(valid)}
        n_docs = len(texts)
        idf = np.zeros(len(self.vocab_), dtype=np.float64)
        for g, idx in self.vocab_.items():
            idf[idx] = np.log((1.0 + n_docs) / (1.0 + df_counts[g])) + 1.0
        self.idf_ = idf
        return self
        
    def transform(self, texts):
        rows, cols, vals = [], [], []
        vocab = self.vocab_
        idf = self.idf_
        sub = self.sublinear_tf
        for r_idx, t in enumerate(texts):
            c = self._extract_ngrams(t)
            for g, cnt in c.items():
                c_idx = vocab.get(g)
                if c_idx is not None:
                    tf = (1.0 + np.log(cnt)) if sub else float(cnt)
                    rows.append(r_idx)
                    cols.append(c_idx)
                    vals.append(tf * idf[c_idx])
        mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(vocab)), dtype=np.float64)
        norms = np.sqrt(np.array(mat.power(2).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        mat = sparse.diags(1.0 / norms) @ mat
        return mat


def fit_sparse_logreg(X_csr, y, C=1.0, maxiter=250):
    n_samples, n_features = X_csr.shape
    n_classes = 3
    Y_oh = np.eye(n_classes)[y]
    
    def loss_and_grad(w):
        W = w.reshape(n_features + 1, n_classes)
        logits = X_csr @ W[1:, :] + W[0:1, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        
        loss = -np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0))) / n_samples
        reg = 0.5 / (C * n_samples) * np.sum(W[1:, :] ** 2)
        
        diff = (probs - Y_oh) / n_samples
        grad_W = np.zeros_like(W)
        grad_W[0, :] = np.sum(diff, axis=0)
        grad_W[1:, :] = (X_csr.T @ diff) + W[1:, :] / (C * n_samples)
        return loss + reg, grad_W.ravel()
        
    w0 = np.zeros((n_features + 1) * n_classes, dtype=np.float64)
    res = minimize(loss_and_grad, w0, method='L-BFGS-B', jac=True, options={'maxiter': maxiter, 'ftol': 1e-6})
    return res.x.reshape(n_features + 1, n_classes)


def predict_sparse_logreg(X_csr, W):
    logits = X_csr @ W[1:, :] + W[0:1, :]
    return softmax(logits, axis=1)


def fit_logreg(X, y, C=1.0, maxiter=150):
    n_samples, n_features = X.shape
    n_classes = 3
    Y_oh = np.eye(n_classes)[y]
    
    def loss_and_grad(w):
        W = w.reshape(n_features, n_classes)
        logits = X @ W
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        
        loss = -np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0))) / n_samples
        reg = 0.5 / (C * n_samples) * np.sum(W[1:, :] ** 2)
        
        diff = (probs - Y_oh) / n_samples
        grad = X.T @ diff
        grad[1:, :] += W[1:, :] / (C * n_samples)
        return loss + reg, grad.ravel()
        
    w0 = np.zeros(n_features * n_classes, dtype=np.float64)
    res = minimize(loss_and_grad, w0, method='L-BFGS-B', jac=True, options={'maxiter': maxiter, 'ftol': 1e-6})
    return res.x.reshape(n_features, n_classes)


def fit_mlp(X, y, n_hidden=48, l2_reg=10.0, seed=42, maxiter=110):
    n_samples, n_in = X.shape
    n_out = 3
    Y_oh = np.eye(n_out)[y]
    rng = np.random.RandomState(seed)
    
    w1_init = rng.randn(n_in, n_hidden) * np.sqrt(2.0 / n_in)
    b1_init = np.zeros(n_hidden)
    w2_init = rng.randn(n_hidden, n_out) * np.sqrt(1.0 / n_hidden)
    b2_init = np.zeros(n_out)
    
    theta0 = np.concatenate([w1_init.ravel(), b1_init, w2_init.ravel(), b2_init])
    s1 = n_in * n_hidden
    s2 = s1 + n_hidden
    s3 = s2 + n_hidden * n_out
    
    def loss_and_grad(theta):
        W1 = theta[:s1].reshape(n_in, n_hidden)
        b1 = theta[s1:s2]
        W2 = theta[s2:s3].reshape(n_hidden, n_out)
        b2 = theta[s3:]
        
        Z1 = X @ W1 + b1
        sigZ1 = expit(Z1)
        H = Z1 * sigZ1
        
        logits = H @ W2 + b2
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        
        loss = -np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0))) / n_samples
        reg = 0.5 * l2_reg * (np.sum(W1 ** 2) + np.sum(W2 ** 2)) / n_samples
        
        dlogits = (probs - Y_oh) / n_samples
        dW2 = H.T @ dlogits + (l2_reg / n_samples) * W2
        db2 = np.sum(dlogits, axis=0)
        
        dH = dlogits @ W2.T
        dZ1 = dH * sigZ1 * (1.0 + Z1 * (1.0 - sigZ1))
        dW1 = X.T @ dZ1 + (l2_reg / n_samples) * W1
        db1 = np.sum(dZ1, axis=0)
        
        grad = np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])
        return loss + reg, grad
        
    res = minimize(loss_and_grad, theta0, method='L-BFGS-B', jac=True, options={'maxiter': maxiter, 'ftol': 1e-5})
    return (res.x[:s1].reshape(n_in, n_hidden), res.x[s1:s2], res.x[s2:s3].reshape(n_hidden, n_out), res.x[s3:])


def predict_proba_mlp(X, params):
    W1, b1, W2, b2 = params
    Z1 = X @ W1 + b1
    H = Z1 * expit(Z1)
    logits = H @ W2 + b2
    return softmax(logits, axis=1)


def add_group_tfidf_features(X_dense, tfidf_probs, post_groups):
    n_rows = X_dense.shape[0]
    extra = np.zeros((n_rows, 18), dtype=np.float64)
    for idxs, clusters, sim_mat in post_groups:
        for cl in clusters:
            k = len(cl)
            triplet_best_pair = None
            if k == 3:
                p_list = [(sim_mat[u, v], u, v) for u, v in combinations(cl, 2)]
                p_list.sort(reverse=True)
                _, u_best, v_best = p_list[0]
                triplet_best_pair = {u_best, v_best}
            fam_mean_tf = np.mean([tfidf_probs[idxs[x]] for x in cl], axis=0)
            for i in cl:
                row_i = idxs[i]
                tf_i = tfidf_probs[row_i]
                other_members = [j for j in cl if j != i]
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    tf_j = tfidf_probs[idxs[j_star]]
                    diff_ij = tf_i - tf_j
                else:
                    diff_ij = np.zeros(9, dtype=np.float64)
                extra[row_i, 0:9] = tf_i - fam_mean_tf
                extra[row_i, 9:18] = diff_ij
    return np.hstack([X_dense, tfidf_probs, extra])


def expand_features_regime(X, include_sq=True):
    k1 = X[:, 40:41]
    k2 = X[:, 41:42]
    k3 = X[:, 42:43]
    tp_pair = X[:, 51:52]
    tp_third = X[:, 52:53]
    k2_small = X[:, 57:58]
    k2_large = X[:, 58:59]
    
    X_clip = np.clip(X, -15.0, 25.0)
    blocks = [np.ones((X.shape[0], 1)), X_clip]
    if include_sq:
        blocks.append(X_clip[:, :93] ** 2)
    blocks.extend([
        X_clip * k1,
        X_clip * k2,
        X_clip * k3,
        X_clip * tp_pair,
        X_clip * tp_third,
        X_clip * k2_small,
        X_clip * k2_large,
    ])
    return np.hstack(blocks)


def get_candidate_sc_pairs(post_groups):
    pairs = []
    for idxs, clusters, sim_mat in post_groups:
        for cl in clusters:
            k = len(cl)
            if k == 2:
                u, v = cl[0], cl[1]
                pairs.append((idxs[u], idxs[v], sim_mat[u, v], 2))
            elif k == 3:
                p_list = [(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)]
                p_list.sort(reverse=True)
                sim_uv, u, v = p_list[0]
                pairs.append((idxs[u], idxs[v], sim_uv, 3))
    return pairs


def pair_antisym_features(row_u, row_v, X_f, probs_lr, probs_mlp):
    duv = np.clip(X_f[row_u] - X_f[row_v], -15.0, 15.0)
    lr_u = np.log(np.clip(probs_lr[row_u, 2], 1e-7, 1.0)) - np.log(np.clip(probs_lr[row_u, 0], 1e-7, 1.0))
    lr_v = np.log(np.clip(probs_lr[row_v, 2], 1e-7, 1.0)) - np.log(np.clip(probs_lr[row_v, 0], 1e-7, 1.0))
    mlp_u = np.log(np.clip(probs_mlp[row_u, 2], 1e-7, 1.0)) - np.log(np.clip(probs_mlp[row_u, 0], 1e-7, 1.0))
    mlp_v = np.log(np.clip(probs_mlp[row_v, 2], 1e-7, 1.0)) - np.log(np.clip(probs_mlp[row_v, 0], 1e-7, 1.0))
    return np.concatenate([[lr_u - lr_v, mlp_u - mlp_v], duv])


def fit_antisym_binary(X_pair, y_pair, C=0.1):
    n_samples, n_features = X_pair.shape
    def loss_and_grad(w):
        logits = X_pair @ w
        probs = expit(logits)
        loss = -np.mean(y_pair * np.log(np.clip(probs, 1e-12, 1.0)) + (1 - y_pair) * np.log(np.clip(1 - probs, 1e-12, 1.0)))
        reg = 0.5 / (C * n_samples) * np.sum(w ** 2)
        grad = (X_pair.T @ (probs - y_pair)) / n_samples + w / (C * n_samples)
        return loss + reg, grad
    w0 = np.zeros(n_features, dtype=np.float64)
    res = minimize(loss_and_grad, w0, method='L-BFGS-B', jac=True, options={'maxiter': 200})
    return res.x


def build_meta_features(probs_lr, probs_mlp, pair_probs, X_f, post_groups):
    n_rows = len(probs_lr)
    ens = 0.55 * probs_lr + 0.45 * probs_mlp
    log_ens = np.log(np.clip(ens, 1e-7, 1.0))
    meta_feats = np.zeros((n_rows, 42), dtype=np.float64)
    
    for idxs, clusters, sim_mat in post_groups:
        n = len(idxs)
        post_ens = np.array([ens[r] for r in idxs])
        post_mean_ens = np.mean(post_ens, axis=0)
        post_max_ens = np.max(post_ens, axis=0)
        post_sum_ens = np.sum(post_ens, axis=0)
        
        for cl in clusters:
            k = len(cl)
            fam_ens = np.array([ens[idxs[x]] for x in cl])
            fam_mean_ens = np.mean(fam_ens, axis=0)
            fam_max_ens = np.max(fam_ens, axis=0)
            
            triplet_best_pair = None
            triplet_third = None
            if k == 3:
                p_list = [(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)]
                p_list.sort(reverse=True)
                _, u_best, v_best = p_list[0]
                triplet_best_pair = {u_best, v_best}
                triplet_third = [x for x in cl if x not in triplet_best_pair][0]
                
            for i in cl:
                r_i = idxs[i]
                other_members = [j for j in cl if j != i]
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    r_j = idxs[j_star]
                    sib_ens = ens[r_j]
                    sib_log_ens = log_ens[r_j]
                    p_pair = pair_probs.get((r_i, r_j), 0.5)
                else:
                    sib_ens = np.zeros(3)
                    sib_log_ens = np.zeros(3)
                    p_pair = 0.5
                    
                if k == 3 and i in triplet_best_pair and triplet_third is not None:
                    third_ens = ens[idxs[triplet_third]]
                else:
                    third_ens = np.zeros(3)
                    
                meta_feats[r_i] = np.concatenate([
                    probs_lr[r_i],
                    probs_mlp[r_i],
                    ens[r_i],
                    log_ens[r_i],
                    sib_ens,
                    ens[r_i] - sib_ens,
                    log_ens[r_i] - sib_log_ens,
                    third_ens,
                    ens[r_i] - fam_mean_ens,
                    ens[r_i] - fam_max_ens,
                    ens[r_i] - post_mean_ens,
                    post_sum_ens,
                    [p_pair, p_pair - 0.5, float(n), float(k), X_f[r_i, 51], X_f[r_i, 52]]
                ])
    return meta_feats


def decode_post_groups(probs, pair_probs, post_groups, X_f,
                       fam2_same_pen=3.5, fam3_dup_pen=5.0, post_cap2_pen=8.0,
                       pair_weight=0.05, post5_min1_pen=4.0, class_bias=(0.0, 0.0, 0.0)):
    preds = np.zeros(len(probs), dtype=int)
    log_p = np.log(np.clip(probs, 1e-7, 1.0)) + np.array(class_bias).reshape(1, 3)
    
    for idxs, clusters, sim_mat in post_groups:
        n = len(idxs)
        if n == 1:
            preds[idxs[0]] = np.argmax(log_p[idxs[0]])
            continue
            
        grids = np.meshgrid(*([[0, 1, 2]] * n), indexing='ij')
        assigns = np.stack([g.ravel() for g in grids], axis=1)
        
        scores = np.zeros(assigns.shape[0], dtype=np.float64)
        for i in range(n):
            scores += log_p[idxs[i], assigns[:, i]]
            
        for cl in clusters:
            if len(cl) == 2:
                u, v = cl[0], cl[1]
                r_u, r_v = idxs[u], idxs[v]
                same_mask = (assigns[:, u] == assigns[:, v])
                if X_f[r_u, 57] > 0.5:
                    scores[same_mask] -= fam2_same_pen * 1.5
                else:
                    scores[same_mask] -= fam2_same_pen * 0.7
                    
                if (r_u, r_v) in pair_probs and pair_weight > 0:
                    p_u_S = np.clip(pair_probs[(r_u, r_v)], 1e-5, 1.0 - 1e-5)
                    mask_uS_vC = (assigns[:, u] == 2) & (assigns[:, v] == 0)
                    mask_uC_vS = (assigns[:, u] == 0) & (assigns[:, v] == 2)
                    scores[mask_uS_vC] += pair_weight * np.log(p_u_S / 0.5)
                    scores[mask_uC_vS] += pair_weight * np.log((1.0 - p_u_S) / 0.5)
                    
            elif len(cl) == 3:
                u, v, w = cl[0], cl[1], cl[2]
                dup_uv = (assigns[:, u] == assigns[:, v])
                dup_uw = (assigns[:, u] == assigns[:, w])
                dup_vw = (assigns[:, v] == assigns[:, w])
                n_dups = dup_uv.astype(int) + dup_uw.astype(int) + dup_vw.astype(int)
                scores -= fam3_dup_pen * n_dups
                
                p_list = [(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)]
                p_list.sort(reverse=True)
                _, a_best, b_best = p_list[0]
                r_a, r_b = idxs[a_best], idxs[b_best]
                if (r_a, r_b) in pair_probs and pair_weight > 0:
                    p_a_S = np.clip(pair_probs[(r_a, r_b)], 1e-5, 1.0 - 1e-5)
                    mask_aS_bC = (assigns[:, a_best] == 2) & (assigns[:, b_best] == 0)
                    mask_aC_bS = (assigns[:, a_best] == 0) & (assigns[:, b_best] == 2)
                    scores[mask_aS_bC] += pair_weight * np.log(p_a_S / 0.5)
                    scores[mask_aC_bS] += pair_weight * np.log((1.0 - p_a_S) / 0.5)
                    
        for c in range(3):
            cnt_c = np.sum(assigns == c, axis=1)
            over_mask = (cnt_c > 2)
            scores[over_mask] -= post_cap2_pen * (cnt_c[over_mask] - 2)
            if n >= 5:
                zero_mask = (cnt_c == 0)
                scores[zero_mask] -= post5_min1_pen
                
        best_a = assigns[np.argmax(scores)]
        for i in range(n):
            preds[idxs[i]] = best_a[i]
            
    return preds


def macro_f1(y_true, y_pred):
    f1s = []
    for c in range(3):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return np.mean(f1s), f1s














# 1. Expand NUM_WORDS with tens in instrumental/dative/prepositional and 'оба/обе'
EXTRA_NUM_WORDS = {
    'двадцатью': 20, 'тридцатью': 30, 'сорока': 40, 'пятьюдесятью': 50,
    'шестьюдесятью': 60, 'семьюдесятью': 70, 'восемьюдесятью': 80, 'девяноста': 90,
    'стами': 100, 'двумястами': 200, 'тремястами': 300, 'четырьмястами': 400,
    'пятьюстами': 500, 'шестьюстами': 600, 'семьюстами': 700, 'восемьюстами': 800, 'девятьюстами': 900,
}
NUM_WORDS_V6 = dict(NUM_WORDS)
NUM_WORDS_V6.update(EXTRA_NUM_WORDS)

# Remove 'оба'/'обе'/'обоих'/'обеих' from NUM_WORDS_V6 so "В обе стороны" doesn't emit a spurious __num_2__ unless needed, or keep them as __both_2__
for w_both in ('оба', 'обе', 'обоих', 'обеих'):
    NUM_WORDS_V6.pop(w_both, None)

# 2. Compound number prefix splitter (supports 1 or 2 prefixes like двадцатипятилетие -> 25 + лет!)
SINGLE_NUM_PREFIXES = sorted([
    ('одно', 1), ('перво', 1), ('двух', 2), ('дву', 2), ('второ', 2),
    ('трех', 3), ('трёх', 3), ('четырех', 4), ('четырёх', 4),
    ('пяти', 5), ('шести', 6), ('семи', 7), ('восьми', 8), ('девяти', 9), ('десяти', 10),
    ('одиннадцати', 11), ('двенадцати', 12), ('тринадцати', 13), ('четырнадцати', 14),
    ('пятнадцати', 15), ('шестнадцати', 16), ('семнадцати', 17), ('восемнадцати', 18),
    ('девятнадцати', 19), ('двадцати', 20), ('тридцати', 30), ('сорока', 40),
    ('пятидесяти', 50), ('шестидесяти', 60), ('семидесяти', 70), ('восьмидесяти', 80), ('девяносто', 90),
    ('сто', 100), ('двухсот', 200), ('трехсот', 300), ('четырехсот', 400), ('пятисот', 500)
], key=lambda x: len(x[0]), reverse=True)

def split_compound_num_word(w):
    w = w.replace('ё', 'е')
    for p1, v1 in SINGLE_NUM_PREFIXES:
        if w.startswith(p1) and len(w) >= len(p1) + 3:
            rem1 = w[len(p1):]
            # Check if rem1 starts with another number prefix (e.g. двадцати + пяти + летие -> 20 + 5 = 25)
            if v1 in (20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400, 500):
                for p2, v2 in SINGLE_NUM_PREFIXES:
                    if v2 < 10 and rem1.startswith(p2) and len(rem1) >= len(p2) + 3:
                        rem2 = rem1[len(p2):]
                        return v1 + v2, ru_stem_v5(rem2)
            return v1, ru_stem_v5(rem1)
    return None, None

def preprocess_emojis_and_symbols(s):
    s = s.lower().replace('ё', 'е')
    # Replace keycap digit emojis 1️⃣..9️⃣, 0️⃣, 🔟
    s = re.sub(r'(\d)\ufe0f?\u20e3', r' \1 ', s)
    s = s.replace('🔟', ' 10 ')
    return s

def normalize_and_extract_v6(s, is_claim=False, ref_text_stems=None):
    s_low = preprocess_emojis_and_symbols(s)
    s_low = re.sub(r'\b(\d{1,3})\s+(\d{3})\b', r'\1\2', s_low)
    
    raw_tokens = TOKEN_RE_V5.findall(s_low)
    stems = []
    i = 0
    n = len(raw_tokens)
    
    while i < n:
        w = raw_tokens[i].strip()
        next_w = raw_tokens[i+1].strip() if i + 1 < n else ""
        
        # Date DD.MM(.YYYY)
        if re.match(r'^(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])(?:\.(?:\d{4}|\d{2}))?$', w):
            parts = w.split('.')
            day, mon = int(parts[0]), int(parts[1])
            stems.extend([f'__date_{day}_{mon}__', f'__num_{day}__', f'__mon_{mon}__'])
            if len(parts) == 3:
                yr = int(parts[2])
                if yr < 100: yr += 2000
                stems.append(f'__num_{yr}__')
            i += 1; continue
            
        # Time HH:MM or HH.MM
        if re.match(r'^(?:[01]?\d|2[0-3])[:\.](?:00|05|10|15|20|25|30|35|40|45|50|55)$', w):
            sep = ':' if ':' in w else '.'
            hr, mn = [int(x) for x in w.split(sep)]
            stems.extend([f'__time_{hr}_{mn}__', f'__num_{hr}__'])
            if mn > 0: stems.append(f'__num_{mn}__')
            i += 1; continue
            
        # Percentage
        if w.endswith('%'):
            w_num = w[:-1].strip().replace('.', ',')
            if ',' in w_num:
                p1, p2 = w_num.split(',', 1)
                stems.extend([f'__pct_{p1}__', f'__dec_{p1}_{p2}__', f'__num_{p1}__'])
            else:
                stems.extend([f'__pct_{w_num}__', f'__num_{w_num}__'])
            i += 1; continue
            
        # Decimal X,Y
        if ',' in w and w[0].isdigit():
            p1, p2 = w.split(',', 1)
            stems.extend([f'__dec_{p1}_{p2}__', f'__num_{p1}__'])
            i += 1; continue
            
        # Nк -> N000
        if (w.endswith('к') or w.endswith('k')) and w[:-1].strip().isdigit():
            vk = int(w[:-1].strip())
            stems.extend([f'__num_{vk}__', f'__num_{vk * 1000}__'])
            i += 1; continue
            
        # Pure digits
        if w.isdigit():
            val = int(w)
            if next_w in ('тысяча', 'тысячи', 'тысяч', 'тыс'):
                stems.extend([f'__num_{val * 1000}__', f'__num_{val}__'])
                i += 2; continue
            elif next_w in ('миллион', 'миллиона', 'миллионов', 'млн'):
                stems.extend([f'__num_{val * 1000000}__', f'__num_{val}__'])
                i += 2; continue
            else:
                stems.append(f'__num_{val}__')
                if next_w.startswith('процент'):
                    stems.append(f'__pct_{val}__')
                if next_w in MONTH_MAP:
                    stems.append(f'__date_{val}_{MONTH_MAP[next_w]}__')
                i += 1; continue
                
        # Word numbers (including "семь целых две десятых"!)
        if w in NUM_WORDS_V6:
            val = 0; curr = 0; j = i
            while j < n and raw_tokens[j].strip() in NUM_WORDS_V6:
                wj = raw_tokens[j].strip()
                v = NUM_WORDS_V6[wj]
                # Break ONLY if previous word was an ordinal < 20 (or single-word ordinal) AND we are not in a multi-word number!
                # Wait: in "тысяча девятьсот семьдесят первом", "первом" is the LAST word of the number, so breaking AFTER an ordinal is fine,
                # EXCEPT when "десятых" or "сотых" follows! And "десятых" is a fraction denominator, not part of integer sum!
                if v >= 1000:
                    curr = (curr if curr > 0 else 1) * v
                    val += curr; curr = 0
                elif v >= 100 and curr > 0 and curr < 10:
                    curr *= v
                else:
                    curr += v
                j += 1
                if is_ordinal_word(wj):
                    break
            total_val = val + curr
            
            # Check if followed by "целых <num> десятых" (decimal written in words!)
            if j < n and raw_tokens[j].strip() in ('целых', 'целая') and j + 2 < n and raw_tokens[j+1].strip() in NUM_WORDS_V6 and raw_tokens[j+2].strip() in ('десятых', 'десятая', 'сотых'):
                frac_v = NUM_WORDS_V6[raw_tokens[j+1].strip()]
                stems.append(f'__dec_{total_val}_{frac_v}__')
                stems.append(f'__num_{total_val}__')
                j += 3
                i = j; continue
                
            stems.append(f'__num_{total_val}__')
            if j < n and raw_tokens[j].strip().startswith('процент'):
                stems.append(f'__pct_{total_val}__')
            if j < n and raw_tokens[j].strip() in MONTH_MAP:
                stems.append(f'__date_{total_val}_{MONTH_MAP[raw_tokens[j].strip()]}__')
            if total_val == 1 and j < n and raw_tokens[j].strip().startswith('мест'):
                stems.append('__syn_leader__')
            i = j; continue
            
        if w in MONTH_MAP:
            stems.append(f'__mon_{MONTH_MAP[w]}__')
            stems.append(ru_stem_v5(w))
            i += 1; continue
        if w in ROMAN_MAP and (next_w[:4] in ('груп', 'век', 'вв', 'ст', 'стол', 'степ', 'глас', 'меро', 'этап', 'тур', 'мест', 'лини') or (i > 0 and raw_tokens[i-1].strip()[:4] in ('глас', 'груп', 'век', 'этап', 'лини'))):
            stems.append(f'__num_{ROMAN_MAP[w]}__')
            i += 1; continue
        if w in ('вдвое', 'вдвойне', 'дважды'):
            stems.append('__num_2__'); i += 1; continue
        if w in ('втрое', 'втройне', 'трижды'):
            stems.append('__num_3__'); i += 1; continue
        if w in ('полтора', 'полутора'):
            stems.extend(['__num_1_5__', '__dec_1_5__']); i += 1; continue
        if w in ('полчаса', 'получаса'):
            stems.extend(['__num_30__', 'минут']); i += 1; continue
            
        # Multi-word phrase synonyms emitted IN-PLACE
        if w == 'еще' and next_w in ('один', 'одна', 'одно', 'одного', 'одной', 'одну'):
            stems.append('__syn_another__')
        if w in ('очередной', 'очередная', 'очередное', 'очередную', 'очередного'):
            stems.append('__syn_another__')
        if w == 'на' and next_w == 'следующий' and i + 2 < n and raw_tokens[i+2].strip() == 'день':
            stems.append('__syn_tomorrow__')
        if w == 'в' and next_w in ('день', 'тот', 'этот') and i + 2 < n and raw_tokens[i+2].strip() in ('публикации', 'объявления', 'же'):
            stems.append('__syn_today__')
        if w == 'за' and next_w == 'день' and i + 2 < n and raw_tokens[i+2].strip() == 'до':
            stems.append('__syn_yesterday__')
        if w == 'не' and next_w in ('менее', 'меньше'):
            stems.append('__syn_more__'); i += 2; continue
        if w == 'не' and next_w in ('более', 'больше'):
            stems.append('__syn_less__'); i += 2; continue
        if w == 'не' and next_w.startswith('поступал'):
            stems.append('__num_0__')

        stags = word_syn_tags_v5(w, next_w)
        pval, rem = split_compound_num_word(w)
        if pval is not None:
            stems.append(f'__num_{pval}__')
            stems.append(rem)
        else:
            if w not in STOPWORDS_V5:
                st = ru_stem_v5(w)
                if st not in STOPWORDS_V5:
                    stems.append(st)
        if stags:
            stems.extend(stags)
        i += 1

    # Contextual date/year arithmetic for claims!
    if is_claim:
        # 1. Replace DD.MM or DD month after "на следующий день после" / "со следующего дня после" / "за день до" / "накануне"
        for marker, delta in [
            ('на следующий день после', +1),
            ('со следующего дня после', +1),
            ('через день после', +1),
            ('за день до', -1),
            ('накануне', -1),
            ('за два дня до', -2),
            ('через два дня после', +2),
            ('за год перед', -1),
            ('за год до', -1),
            ('в следующем после', +1),
        ]:
            if marker in s_low:
                after_part = s_low.split(marker, 1)[1]
                # Limit after_part to the first 35 chars so we don't grab a number from the next clause!
                after_short = after_part[:35]
                sub_stems = normalize_and_extract_v6(after_short, is_claim=False)[1]
                # Check if there is a __date_D_M__ token first!
                date_toks = [t for t in sub_stems if t.startswith('__date_')]
                if date_toks and marker not in ('за год перед', 'за год до', 'в следующем после'):
                    dt = date_toks[0]
                    _, d_str, m_str = dt.strip('_').split('_')
                    d_val, m_val = int(d_str), int(m_str)
                    new_d = d_val + delta
                    old_num = f'__num_{d_val}__'
                    new_num = f'__num_{new_d}__'
                    new_dt = f'__date_{new_d}_{m_val}__'
                    stems = [new_dt if tok == dt else (new_num if tok == old_num else tok) for tok in stems]
                else:
                    num_toks = [t for t in sub_stems if t.startswith('__num_')]
                    for nt in num_toks:
                        try:
                            v = int(nt[6:-2])
                            is_yr_marker = marker in ('за год перед', 'за год до', 'в следующем после')
                            if (is_yr_marker and 1800 <= v <= 2100) or (not is_yr_marker and 1 <= v <= 31):
                                old_tok = f'__num_{v}__'
                                new_tok = f'__num_{v + delta}__'
                                stems = [new_tok if tok == old_tok else tok for tok in stems]
                                break
                        except ValueError:
                            pass

        if any(m in s_low for m in ('до конца июля', 'до конца августа', 'до конца мая', 'до конца октября', 'до конца декабря', 'до конца марта', 'до конца января')):
            for idx_t, t in enumerate(list(stems)):
                if t.startswith('__num_'):
                    v = int(t[6:-2])
                    if 1 <= v <= 30:
                        stems[idx_t] = f'__num_{31 - v}__'
                        break
        if any(m in s_low for m in ('до конца июня', 'до конца сентября', 'до конца ноября', 'до конца апреля')):
            for idx_t, t in enumerate(list(stems)):
                if t.startswith('__num_'):
                    v = int(t[6:-2])
                    if 1 <= v <= 29:
                        stems[idx_t] = f'__num_{30 - v}__'
                        break
        if 'в три дня после' in s_low:
            for m in re.finditer(r'в три дня после\s+(\d{1,2})\b', s_low):
                d = int(m.group(1))
                stems.extend([f'__num_{d+1}__', f'__num_{d+2}__', f'__num_{d+3}__'])
                
        # Year difference resolution: "за N лет до" or "через N лет после" when ref_text_stems has years in 1700..2030!
        if ref_text_stems is not None and ('лет до' in s_low or 'лет после' in s_low or 'спустя' in s_low):
            text_years = sorted([int(t[6:-2]) for t in ref_text_stems if t.startswith('__num_') and t[6:-2].isdigit() and 1700 <= int(t[6:-2]) <= 2030])
            if len(text_years) >= 2:
                diffs_yr = {abs(y2 - y1) for y1 in text_years for y2 in text_years if y1 != y2}
                for dy in diffs_yr:
                    if f'__num_{dy}__' in stems:
                        # Add a special marker that the year difference matches the text!
                        stems.append(f'__yrdiff_{dy}__')

    # If this is text, also add __yrdiff_D__ for any pair of years in text!
    if not is_claim:
        text_years = sorted([int(t[6:-2]) for t in stems if t.startswith('__num_') and t[6:-2].isdigit() and 1700 <= int(t[6:-2]) <= 2030])
        if len(text_years) >= 2:
            for y1 in text_years:
                for y2 in text_years:
                    if y2 > y1 and (y2 - y1) <= 300:
                        stems.append(f'__yrdiff_{y2 - y1}__')
                        stems.append(f'__num_{y2 - y1}__')

    return set(stems), stems





# Vectorized across features histogram GBT!
class UltraFastHistGBT:
    def __init__(self, n_estimators=120, learning_rate=0.065, max_depth=4, min_samples_leaf=20,
                 l2_reg=8.0, n_bins=32, subsample=0.8, colsample=0.75, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.n_bins = n_bins
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed
        self.bin_edges_ = []
        self.trees_ = []
        self.init_logits_ = None

    def _bin_data(self, X, fit=False):
        n_samples, n_features = X.shape
        if fit:
            self.bin_edges_ = []
            for j in range(n_features):
                col = X[:, j]
                uniq = np.unique(col)
                if len(uniq) <= self.n_bins:
                    edges = uniq[:-1] + 0.5 * np.diff(uniq)
                else:
                    qs = np.linspace(0, 100, self.n_bins + 1)[1:-1]
                    edges = np.unique(np.percentile(col, qs))
                self.bin_edges_.append(edges)
        X_binned = np.zeros((n_samples, n_features), dtype=np.int32)
        for j in range(n_features):
            if len(self.bin_edges_[j]) > 0:
                X_binned[:, j] = np.searchsorted(self.bin_edges_[j], X[:, j], side='right')
        return X_binned

    def _build_tree(self, X_b, g, h, feat_indices, depth):
        n_node = len(g)
        leaf_val = -np.sum(g) / (np.sum(h) + self.l2_reg)
        if depth >= self.max_depth or n_node < 2 * self.min_samples_leaf:
            return ('leaf', leaf_val)

        G_tot = np.sum(g)
        H_tot = np.sum(h)
        base_gain = (G_tot ** 2) / (H_tot + self.l2_reg)

        # Vectorized histogram accumulation over all selected features at once!
        n_f = len(feat_indices)
        B = self.n_bins + 1
        sub_Xb = X_b[:, feat_indices] # shape (n_node, n_f)
        offsets = np.arange(n_f, dtype=np.int32).reshape(1, n_f) * B
        flat_bins = (sub_Xb + offsets).ravel()
        g_rep = np.repeat(g, n_f)
        h_rep = np.repeat(h, n_f)

        G_hist = np.bincount(flat_bins, weights=g_rep, minlength=n_f * B).reshape(n_f, B)
        H_hist = np.bincount(flat_bins, weights=h_rep, minlength=n_f * B).reshape(n_f, B)
        Cnt_hist = np.bincount(flat_bins, minlength=n_f * B).reshape(n_f, B)

        G_left = np.cumsum(G_hist, axis=1)[:, :-1]
        H_left = np.cumsum(H_hist, axis=1)[:, :-1]
        Cnt_left = np.cumsum(Cnt_hist, axis=1)[:, :-1]

        valid = (Cnt_left >= self.min_samples_leaf) & ((n_node - Cnt_left) >= self.min_samples_leaf)
        if not np.any(valid):
            return ('leaf', leaf_val)

        G_right = G_tot - G_left
        H_right = H_tot - H_left
        gains = (G_left ** 2) / (H_left + self.l2_reg) + (G_right ** 2) / (H_right + self.l2_reg) - base_gain
        gains[~valid] = -1e9

        flat_best = int(np.argmax(gains))
        best_f_local, best_bin = divmod(flat_best, B - 1)
        best_gain = gains[best_f_local, best_bin]

        if best_gain <= 1e-4:
            return ('leaf', leaf_val)

        best_feat = int(feat_indices[best_f_local])
        left_mask = (X_b[:, best_feat] <= best_bin)
        right_mask = ~left_mask
        left_child = self._build_tree(X_b[left_mask], g[left_mask], h[left_mask], feat_indices, depth + 1)
        right_child = self._build_tree(X_b[right_mask], g[right_mask], h[right_mask], feat_indices, depth + 1)
        return ('node', best_feat, best_bin, left_child, right_child)

    def _predict_tree(self, tree, X_b):
        if tree[0] == 'leaf':
            return np.full(X_b.shape[0], tree[1], dtype=np.float64)
        _, f_idx, b_thr, left_c, right_c = tree
        out = np.empty(X_b.shape[0], dtype=np.float64)
        l_mask = (X_b[:, f_idx] <= b_thr)
        if np.any(l_mask):
            out[l_mask] = self._predict_tree(left_c, X_b[l_mask])
        if np.any(~l_mask):
            out[~l_mask] = self._predict_tree(right_c, X_b[~l_mask])
        return out

    def fit(self, X, y):
        n_samples, n_features = X.shape
        X_b = self._bin_data(X, fit=True)
        Y_oh = np.eye(3)[y]
        counts = np.bincount(y, minlength=3) / n_samples
        self.init_logits_ = np.log(np.clip(counts, 1e-5, 1.0))
        logits = np.tile(self.init_logits_, (n_samples, 1))
        rng = np.random.RandomState(self.seed)

        self.trees_ = []
        n_sub = int(self.subsample * n_samples)
        n_col = max(1, int(self.colsample * n_features))

        for m in range(self.n_estimators):
            probs = softmax(logits, axis=1)
            trees_m = []
            for c in range(3):
                g = probs[:, c] - Y_oh[:, c]
                h = np.clip(probs[:, c] * (1.0 - probs[:, c]), 1e-4, 1.0)
                if self.subsample < 1.0:
                    sub_idx = rng.choice(n_samples, size=n_sub, replace=False)
                else:
                    sub_idx = np.arange(n_samples)
                feat_idx = rng.choice(n_features, size=n_col, replace=False)
                tree = self._build_tree(X_b[sub_idx], g[sub_idx], h[sub_idx], feat_idx, depth=0)
                trees_m.append(tree)
                logits[:, c] += self.learning_rate * self._predict_tree(tree, X_b)
            self.trees_.append(trees_m)
        return self

    def predict_proba(self, X):
        X_b = self._bin_data(X, fit=False)
        logits = np.tile(self.init_logits_, (X_b.shape[0], 1))
        for trees_m in self.trees_:
            for c in range(3):
                logits[:, c] += self.learning_rate * self._predict_tree(trees_m[c], X_b)
        return softmax(logits, axis=1)



def get_segs_v6(text):
    raw_segs = SEG_SPLIT_RE_V5.split(text)
    segs = []
    for s in raw_segs:
        s = s.strip()
        if len(s) >= 2:
            st_set, st_list = normalize_and_extract_v6(s, is_claim=False)
            if st_set:
                segs.append((st_set, st_list, char_ngrams(st_set, 4)))
    if not segs:
        st_set, st_list = normalize_and_extract_v6(text, is_claim=False)
        segs.append((st_set, st_list, char_ngrams(st_set, 4)))
    return segs


def extract_addon_v6(df, post_groups):
    """Извлекает 20 высокоточных признаков v6 (составные числительные, дроби, эмодзи-цифры, разницы годов)."""
    n_rows = len(df)
    addon = np.zeros((n_rows, 20), dtype=np.float64)
    for idxs, clusters, sim_mat in post_groups:
        text = df["text"].iloc[idxs[0]]
        claims_raw = [df["claim"].iloc[r] for r in idxs]
        
        t_stems, t_list = normalize_and_extract_v6(text, is_claim=False)
        t_char4 = char_ngrams(t_stems, 4)
        t_segs = get_segs_v6(text)
        t_pref4 = {w[:4] for w in t_stems if len(w) >= 4 and not w.startswith('__')}
        
        seg_df = Counter()
        for s_set, _, _ in t_segs:
            for w in s_set:
                seg_df[w] += 1
        n_segs = len(t_segs)
        seg_idf = {w: 1.0 + np.log((1.0 + n_segs) / (1.0 + df_c)) for w, df_c in seg_df.items()}
        
        c_data = [normalize_and_extract_v6(c, is_claim=True, ref_text_stems=t_stems) for c in claims_raw]
        
        for cl in clusters:
            k = len(cl)
            triplet_best_pair = None
            triplet_third = None
            if k == 3:
                p_list = sorted([(sim_mat[u, v], u, v) for u, v in combinations(cl, 2)], reverse=True)
                triplet_best_pair = {p_list[0][1], p_list[0][2]}
                triplet_third = [x for x in cl if x not in triplet_best_pair][0]
                
            for i in cl:
                r_i = idxs[i]
                si, li = c_data[i]
                stem_cov_v6 = len(si & t_stems) / max(1, len(si))
                stem_unm_v6 = len(si - t_stems)
                
                clauses = split_clauses(claims_raw[i])
                cl_covs6, cl_unms6 = [], []
                for cl_str in clauses:
                    cl_st6, _ = normalize_and_extract_v6(cl_str, is_claim=True, ref_text_stems=t_stems)
                    cl_ct6 = {w for w in cl_st6 if w not in CLAIM_META_STEMS and not w.startswith('__syn_')}
                    if not cl_ct6:
                        cl_covs6.append(1.0); cl_unms6.append(0)
                    else:
                        unm_cl6 = {w for w in (cl_ct6 - t_stems) if not (len(w) >= 4 and not w.startswith('__') and w[:4] in t_pref4)}
                        cl_covs6.append(1.0 - len(unm_cl6) / len(cl_ct6))
                        cl_unms6.append(len(unm_cl6))
                cl_min_cov6 = min(cl_covs6)
                cl_max_unm6 = max(cl_unms6)
                
                other_members = [j for j in cl if j != i]
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    sj, lj = c_data[j_star]
                    edit_i, edit_j, local_ctx = get_edit_span_and_context(li, lj)
                    shared_ij = si & sj
                    
                    b_i, seg_i, w_i = score_edit_span_v5(edit_i, local_ctx, shared_ij, t_segs, t_list, t_char4, seg_idf)
                    b_j, seg_j, w_j = score_edit_span_v5(edit_j, local_ctx, shared_ij, t_segs, t_list, t_char4, seg_idf)
                    
                    ex_i = len(edit_i & t_stems) / max(1, len(edit_i)) if edit_i else 0.5
                    ex_j = len(edit_j & t_stems) / max(1, len(edit_j)) if edit_j else 0.5
                    
                    num_ei = {w for w in edit_i if w.startswith(('__num_', '__time_', '__date_', '__dec_', '__pct_', '__mon_', '__yrdiff_'))}
                    num_ej = {w for w in edit_j if w.startswith(('__num_', '__time_', '__date_', '__dec_', '__pct_', '__mon_', '__yrdiff_'))}
                    ns_i = len(num_ei & t_stems) / len(num_ei) if num_ei else 0.5
                    ns_j = len(num_ej & t_stems) / len(num_ej) if num_ej else 0.5
                    
                    sib3_i, sib3_j = 0.0, 0.0
                    if k == 3 and i in triplet_best_pair and triplet_third is not None:
                        sw = c_data[triplet_third][0]
                        sib3_i = len(edit_i & sw) / max(1, len(edit_i)) if edit_i else 0.0
                        sib3_j = len(edit_j & sw) / max(1, len(edit_j)) if edit_j else 0.0
                        
                    comb_i = 0.45 * b_i + 0.25 * seg_i + 0.30 * w_i + 0.35 * sib3_i
                    comb_j = 0.45 * b_j + 0.25 * seg_j + 0.30 * w_j + 0.35 * sib3_j
                    num_diff_ij = ns_i - ns_j
                    sib3_diff_ij = sib3_i - sib3_j
                else:
                    b_i = b_j = seg_i = seg_j = w_i = w_j = ex_i = ex_j = comb_i = comb_j = num_diff_ij = sib3_diff_ij = 0.0
                    
                addon[r_i] = [
                    stem_cov_v6, float(stem_unm_v6),
                    cl_min_cov6, float(cl_max_unm6),
                    b_i, b_j, b_i - b_j,
                    seg_i, seg_j, seg_i - seg_j,
                    w_i, w_j, w_i - w_j,
                    ex_i, ex_j, ex_i - ex_j,
                    num_diff_ij, sib3_diff_ij,
                    comb_i, comb_i - comb_j
                ]
    return addon


def pair_antisym_v6(row_u, row_v, X_f, p_lr, p_mlp, p_gbt):
    duv = np.clip(X_f[row_u] - X_f[row_v], -15.0, 15.0)
    lr_lo = (np.log(np.clip(p_lr[row_u, 2], 1e-7, 1.0)) - np.log(np.clip(p_lr[row_u, 0], 1e-7, 1.0))) -             (np.log(np.clip(p_lr[row_v, 2], 1e-7, 1.0)) - np.log(np.clip(p_lr[row_v, 0], 1e-7, 1.0)))
    mlp_lo = (np.log(np.clip(p_mlp[row_u, 2], 1e-7, 1.0)) - np.log(np.clip(p_mlp[row_u, 0], 1e-7, 1.0))) -              (np.log(np.clip(p_mlp[row_v, 2], 1e-7, 1.0)) - np.log(np.clip(p_mlp[row_v, 0], 1e-7, 1.0)))
    gbt_lo = (np.log(np.clip(p_gbt[row_u, 2], 1e-7, 1.0)) - np.log(np.clip(p_gbt[row_u, 0], 1e-7, 1.0))) -              (np.log(np.clip(p_gbt[row_v, 2], 1e-7, 1.0)) - np.log(np.clip(p_gbt[row_v, 0], 1e-7, 1.0)))
    return np.concatenate([[lr_lo, mlp_lo, gbt_lo], duv])


def build_meta_features_v6(p_lr, p_mlp, p_gbt, pair_probs, X_f, post_groups):
    n_rows = len(p_lr)
    ens = 0.30 * p_lr + 0.20 * p_mlp + 0.50 * p_gbt
    log_ens = np.log(np.clip(ens, 1e-7, 1.0))
    log_gbt = np.log(np.clip(p_gbt, 1e-7, 1.0))
    meta_list = [None] * n_rows
    
    for idxs, clusters, sim_mat in post_groups:
        n = len(idxs)
        post_ens = np.array([ens[r] for r in idxs])
        post_mean_ens = np.mean(post_ens, axis=0)
        post_max_ens = np.max(post_ens, axis=0)
        post_sum_ens = np.sum(post_ens, axis=0)
        
        for cl in clusters:
            k = len(cl)
            fam_ens = np.array([ens[idxs[x]] for x in cl])
            fam_mean_ens = np.mean(fam_ens, axis=0)
            fam_max_ens = np.max(fam_ens, axis=0)
            
            triplet_best_pair = None
            triplet_third = None
            if k == 3:
                p_list = sorted([(sim_mat[a, b], a, b) for a, b in combinations(cl, 2)], reverse=True)
                triplet_best_pair = {p_list[0][1], p_list[0][2]}
                triplet_third = [x for x in cl if x not in triplet_best_pair][0]
                
            for i in cl:
                r_i = idxs[i]
                other_members = [j for j in cl if j != i]
                if other_members:
                    if k == 3 and i in triplet_best_pair:
                        j_star = [x for x in triplet_best_pair if x != i][0]
                    else:
                        j_star = max(other_members, key=lambda j: sim_mat[i, j])
                    r_j = idxs[j_star]
                    sib_ens = ens[r_j]
                    sib_log_ens = log_ens[r_j]
                    sib_gbt = p_gbt[r_j]
                    sib_log_gbt = log_gbt[r_j]
                    p_pair = pair_probs.get((r_i, r_j), 0.5)
                else:
                    sib_ens = np.zeros(3); sib_log_ens = np.zeros(3)
                    sib_gbt = np.zeros(3); sib_log_gbt = np.zeros(3)
                    p_pair = 0.5
                    
                if k == 3 and i in triplet_best_pair and triplet_third is not None:
                    third_ens = ens[idxs[triplet_third]]
                elif k == 3 and i == triplet_third:
                    pair_idxs = [idxs[x] for x in triplet_best_pair]
                    third_ens = np.mean([ens[px] for px in pair_idxs], axis=0)
                else:
                    third_ens = np.zeros(3)
                    
                meta_list[r_i] = np.concatenate([
                    p_lr[r_i],                  # 3
                    p_mlp[r_i],                 # 3
                    p_gbt[r_i],                 # 3
                    ens[r_i],                   # 3
                    log_ens[r_i],               # 3
                    log_gbt[r_i],               # 3
                    sib_ens,                    # 3
                    ens[r_i] - sib_ens,         # 3
                    log_ens[r_i] - sib_log_ens, # 3
                    p_gbt[r_i] - sib_gbt,       # 3
                    log_gbt[r_i] - sib_log_gbt, # 3
                    third_ens,                  # 3
                    ens[r_i] - third_ens,       # 3
                    ens[r_i] - fam_mean_ens,    # 3
                    ens[r_i] - fam_max_ens,     # 3
                    ens[r_i] - post_mean_ens,   # 3
                    ens[r_i] - post_max_ens,    # 3
                    post_sum_ens,               # 3
                    [p_pair, p_pair - 0.5, float(n), float(k), X_f[r_i, 51], X_f[r_i, 52], X_f[r_i, 57], X_f[r_i, 58]] # 8
                ])
    return np.array(meta_list, dtype=np.float64)


# ==============================================================================
# 5. ОСНОВНОЙ ПАЙПЛАЙН ОБУЧЕНИЯ, ВАЛИДАЦИИ И ПРЕДСКАЗАНИЯ
# ==============================================================================

def find_data_files():
    candidates = [
        Path("."),
        Path("/working_dir/c_033745ec251bf2a8/user_uploaded_files/ttl=63d/user_uploaded"),
    ]
    for d in candidates:
        if (d / "train.csv").exists() and (d / "test.csv").exists():
            return d / "train.csv", d / "test.csv"
        if (d / "train (2).csv").exists() and (d / "test (2).csv").exists():
            return d / "train (2).csv", d / "test (2).csv"
    raise FileNotFoundError("Не найдены файлы train.csv / test.csv")


def main():
    t_start = time.time()
    np.random.seed(SEED)
    
    train_path, test_path = find_data_files()
    print(f"Загрузка данных из: {train_path} и {test_path}")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y_train = np.array([LABEL2ID[l] for l in train["label"]])
    
    unique_texts = train["text"].unique()
    rng = np.random.RandomState(SEED)
    shuffled_texts = unique_texts.copy()
    rng.shuffle(shuffled_texts)
    text2fold = {t: i % 5 for i, t in enumerate(shuffled_texts)}
    folds = np.array([text2fold[t] for t in train["text"]])
    
    print("Этап 1/4: Извлечение структурных, клаузных и посегментных признаков (v3 + v5 + v6)...")
    X_tr_v3, addon_tr, train_groups, unm_tr, diff_tr, cnorm_tr = extract_all_features(train)
    X_te_v3, addon_te, test_groups, unm_te, diff_te, cnorm_te = extract_all_features(test)
    addon_tr_v6 = extract_addon_v6(train, train_groups)
    addon_te_v6 = extract_addon_v6(test, test_groups)
    print(f"  Признаки извлечены за {time.time() - t_start:.1f}с: X_tr={X_tr_v3.shape}, v5={addon_tr.shape}, v6={addon_tr_v6.shape}")
    
    print("Этап 2/4: Обучение 5-фолдовых TF-IDF моделей по 3 текстовым представлениям...")
    oof_tfidf = np.zeros((len(train), 9), dtype=np.float64)
    test_tfidf = np.zeros((len(test), 9), dtype=np.float64)
    
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        
        v1_char = FastTfidfVectorizer(mode='char_wb', ngram_range=(2, 5), min_df=3, max_features=20000).fit(train["claim"].iloc[tr_idx])
        v1_word = FastTfidfVectorizer(mode='word', ngram_range=(1, 2), min_df=2, max_features=15000).fit([cnorm_tr[i] for i in tr_idx])
        X_tr_1 = sparse.hstack([v1_char.transform(train["claim"].iloc[tr_idx]), v1_word.transform([cnorm_tr[i] for i in tr_idx])]).tocsr()
        X_va_1 = sparse.hstack([v1_char.transform(train["claim"].iloc[va_idx]), v1_word.transform([cnorm_tr[i] for i in va_idx])]).tocsr()
        X_te_1 = sparse.hstack([v1_char.transform(test["claim"]), v1_word.transform(cnorm_te)]).tocsr()
        W1 = fit_sparse_logreg(X_tr_1, y_train[tr_idx], C=0.8)
        oof_tfidf[va_idx, 0:3] = predict_sparse_logreg(X_va_1, W1)
        test_tfidf[:, 0:3] += predict_sparse_logreg(X_te_1, W1) / 5.0
        
        v2_word = FastTfidfVectorizer(mode='word', ngram_range=(1, 2), min_df=2, max_features=10000).fit([unm_tr[i] for i in tr_idx])
        v2_char = FastTfidfVectorizer(mode='char_wb', ngram_range=(3, 5), min_df=3, max_features=10000).fit([unm_tr[i] for i in tr_idx])
        X_tr_2 = sparse.hstack([v2_word.transform([unm_tr[i] for i in tr_idx]), v2_char.transform([unm_tr[i] for i in tr_idx])]).tocsr()
        X_va_2 = sparse.hstack([v2_word.transform([unm_tr[i] for i in va_idx]), v2_char.transform([unm_tr[i] for i in va_idx])]).tocsr()
        X_te_2 = sparse.hstack([v2_word.transform(unm_te), v2_char.transform(unm_te)]).tocsr()
        W2 = fit_sparse_logreg(X_tr_2, y_train[tr_idx], C=0.5)
        oof_tfidf[va_idx, 3:6] = predict_sparse_logreg(X_va_2, W2)
        test_tfidf[:, 3:6] += predict_sparse_logreg(X_te_2, W2) / 5.0
        
        v3_word = FastTfidfVectorizer(mode='word', ngram_range=(1, 2), min_df=2, max_features=8000).fit([diff_tr[i] for i in tr_idx])
        v3_char = FastTfidfVectorizer(mode='char_wb', ngram_range=(2, 5), min_df=2, max_features=8000).fit([diff_tr[i] for i in tr_idx])
        X_tr_3 = sparse.hstack([v3_word.transform([diff_tr[i] for i in tr_idx]), v3_char.transform([diff_tr[i] for i in tr_idx])]).tocsr()
        X_va_3 = sparse.hstack([v3_word.transform([diff_tr[i] for i in va_idx]), v3_char.transform([diff_tr[i] for i in va_idx])]).tocsr()
        X_te_3 = sparse.hstack([v3_word.transform(diff_te), v3_char.transform(diff_te)]).tocsr()
        W3 = fit_sparse_logreg(X_tr_3, y_train[tr_idx], C=0.5)
        oof_tfidf[va_idx, 6:9] = predict_sparse_logreg(X_va_3, W3)
        test_tfidf[:, 6:9] += predict_sparse_logreg(X_te_3, W3) / 5.0
        
    X_full_tr = add_group_tfidf_features(X_tr_v3, oof_tfidf, train_groups)
    X_full_te = add_group_tfidf_features(X_te_v3, test_tfidf, test_groups)
    
    X_all_tr = np.hstack([X_full_tr, addon_tr, addon_tr_v6])
    X_all_te = np.hstack([X_full_te, addon_te, addon_te_v6])
    
    X_exp_v3_tr = expand_features_regime(X_full_tr, include_sq=True)
    X_exp_v3_te = expand_features_regime(X_full_te, include_sq=True)
    
    X_exp_v6_tr = expand_features_regime(X_all_tr, include_sq=False)
    X_exp_v6_te = expand_features_regime(X_all_te, include_sq=False)
    
    print("Этап 3/4: Обучение ансамбля первого уровня (LogReg + SiLU MLP + UltraFastHistGBT)...")
    oof_lr_v3 = np.zeros((len(train), 3)); test_lr_v3 = np.zeros((len(test), 3))
    oof_lr_v6 = np.zeros((len(train), 3)); test_lr_v6 = np.zeros((len(test), 3))
    oof_mlp_v3 = np.zeros((len(train), 3)); test_mlp_v3 = np.zeros((len(test), 3))
    oof_mlp_v6 = np.zeros((len(train), 3)); test_mlp_v6 = np.zeros((len(test), 3))
    oof_gbt = np.zeros((len(train), 3)); test_gbt = np.zeros((len(test), 3))
    
    for f in range(5):
        tr_m = (folds != f)
        va_m = (folds == f)
        
        m3 = np.mean(X_exp_v3_tr[tr_m, 1:], axis=0, keepdims=True)
        s3 = np.std(X_exp_v3_tr[tr_m, 1:], axis=0, keepdims=True) + 1e-5
        X_tr_e3 = X_exp_v3_tr[tr_m].copy(); X_tr_e3[:, 1:] = (X_tr_e3[:, 1:] - m3) / s3
        X_va_e3 = X_exp_v3_tr[va_m].copy(); X_va_e3[:, 1:] = (X_va_e3[:, 1:] - m3) / s3
        X_te_e3 = X_exp_v3_te.copy(); X_te_e3[:, 1:] = (X_te_e3[:, 1:] - m3) / s3
        for C_val in [0.05, 0.2, 0.8]:
            W = fit_logreg(X_tr_e3, y_train[tr_m], C=C_val, maxiter=140)
            oof_lr_v3[va_m] += softmax(X_va_e3 @ W, axis=1) / 3.0
            test_lr_v3 += softmax(X_te_e3 @ W, axis=1) / 15.0
            
        m6 = np.mean(X_exp_v6_tr[tr_m, 1:], axis=0, keepdims=True)
        s6 = np.std(X_exp_v6_tr[tr_m, 1:], axis=0, keepdims=True) + 1e-5
        X_tr_e6 = X_exp_v6_tr[tr_m].copy(); X_tr_e6[:, 1:] = (X_tr_e6[:, 1:] - m6) / s6
        X_va_e6 = X_exp_v6_tr[va_m].copy(); X_va_e6[:, 1:] = (X_va_e6[:, 1:] - m6) / s6
        X_te_e6 = X_exp_v6_te.copy(); X_te_e6[:, 1:] = (X_te_e6[:, 1:] - m6) / s6
        for C_val in [0.05, 0.2, 0.8]:
            W = fit_logreg(X_tr_e6, y_train[tr_m], C=C_val, maxiter=140)
            oof_lr_v6[va_m] += softmax(X_va_e6 @ W, axis=1) / 3.0
            test_lr_v6 += softmax(X_te_e6 @ W, axis=1) / 15.0
            
        X_c3_tr = np.clip(X_full_tr, -15.0, 25.0)
        X_c3_te = np.clip(X_full_te, -15.0, 25.0)
        mf3 = np.mean(X_c3_tr[tr_m], axis=0, keepdims=True)
        sf3 = np.std(X_c3_tr[tr_m], axis=0, keepdims=True) + 1e-5
        X_tr_f3 = (X_c3_tr[tr_m] - mf3) / sf3
        X_va_f3 = (X_c3_tr[va_m] - mf3) / sf3
        X_te_f3 = (X_c3_te - mf3) / sf3
        for seed, nh, reg in [(42, 48, 8.0), (101, 64, 12.0), (202, 32, 6.0)]:
            params = fit_mlp(X_tr_f3, y_train[tr_m], n_hidden=nh, l2_reg=reg, seed=seed, maxiter=100)
            oof_mlp_v3[va_m] += predict_proba_mlp(X_va_f3, params) / 3.0
            test_mlp_v3 += predict_proba_mlp(X_te_f3, params) / 15.0
            
        X_c6_tr = np.clip(X_all_tr, -15.0, 25.0)
        X_c6_te = np.clip(X_all_te, -15.0, 25.0)
        mf6 = np.mean(X_c6_tr[tr_m], axis=0, keepdims=True)
        sf6 = np.std(X_c6_tr[tr_m], axis=0, keepdims=True) + 1e-5
        X_tr_f6 = (X_c6_tr[tr_m] - mf6) / sf6
        X_va_f6 = (X_c6_tr[va_m] - mf6) / sf6
        X_te_f6 = (X_c6_te - mf6) / sf6
        for seed, nh, reg in [(42, 48, 8.0), (101, 64, 12.0), (202, 32, 6.0)]:
            params = fit_mlp(X_tr_f6, y_train[tr_m], n_hidden=nh, l2_reg=reg, seed=seed, maxiter=100)
            oof_mlp_v6[va_m] += predict_proba_mlp(X_va_f6, params) / 3.0
            test_mlp_v6 += predict_proba_mlp(X_te_f6, params) / 15.0
            
        gbt_specs = [
            (130, 0.06, 4, 20, 8.0, 0.80, 0.70, 42 + f),
            (130, 0.05, 5, 25, 12.0, 0.80, 0.65, 142 + f),
            (150, 0.06, 3, 15, 6.0, 0.85, 0.75, 242 + f),
            (120, 0.055, 4, 18, 10.0, 0.75, 0.70, 342 + f),
        ]
        for ne, lr, md, msl, l2r, sub_s, col_s, sd in gbt_specs:
            gbt_m = UltraFastHistGBT(n_estimators=ne, learning_rate=lr, max_depth=md,
                                     min_samples_leaf=msl, l2_reg=l2r, subsample=sub_s,
                                     colsample=col_s, seed=sd).fit(X_all_tr[tr_m], y_train[tr_m])
            oof_gbt[va_m] += gbt_m.predict_proba(X_all_tr[va_m]) / len(gbt_specs)
            test_gbt += gbt_m.predict_proba(X_all_te) / (5.0 * len(gbt_specs))
            
    oof_lr_avg = 0.40 * oof_lr_v3 + 0.60 * oof_lr_v6
    test_lr_avg = 0.40 * test_lr_v3 + 0.60 * test_lr_v6
    
    oof_mlp_avg = 0.40 * oof_mlp_v3 + 0.60 * oof_mlp_v6
    test_mlp_avg = 0.40 * test_mlp_v3 + 0.60 * test_mlp_v6
    
    oof_blend1 = 0.30 * oof_lr_avg + 0.20 * oof_mlp_avg + 0.50 * oof_gbt
    test_blend1 = 0.30 * test_lr_avg + 0.20 * test_mlp_avg + 0.50 * test_gbt
    
    f1_b, f1s_b = macro_f1(y_train, np.argmax(oof_blend1, axis=1))
    print(f"  OOF Macro-F1 ансамбля 1-го уровня (до мета-стэкинга): {f1_b*100:.2f} | {[round(x*100, 2) for x in f1s_b]}")
    
    print("Этап 4/4: Обучение парного классификатора, мета-стэкинга 2-го уровня и декодирование 3^n...")
    cand_pairs_tr = get_candidate_sc_pairs(train_groups)
    cand_pairs_te = get_candidate_sc_pairs(test_groups)
    
    oof_pair_probs = {}
    test_pair_probs = {(r_u, r_v): 0.0 for r_u, r_v, _, _ in cand_pairs_te}
    
    for f in range(5):
        X_tr_p, y_tr_p = [], []
        va_pairs = []
        for r_u, r_v, _, _ in cand_pairs_tr:
            if folds[r_u] != f:
                if {y_train[r_u], y_train[r_v]} == {0, 2}:
                    feat = pair_antisym_v6(r_u, r_v, X_all_tr, oof_lr_avg, oof_mlp_avg, oof_gbt)
                    lbl = 1.0 if y_train[r_u] == 2 else 0.0
                    X_tr_p.append(feat); y_tr_p.append(lbl)
                    X_tr_p.append(-feat); y_tr_p.append(1.0 - lbl)
            else:
                va_pairs.append((r_u, r_v))
        X_tr_p = np.array(X_tr_p)
        y_tr_p = np.array(y_tr_p)
        std_p = np.std(X_tr_p, axis=0, keepdims=True) + 1e-5
        X_tr_p_norm = X_tr_p / std_p
        
        w_p = np.zeros(X_tr_p.shape[1])
        for C_v in [0.02, 0.05, 0.15]:
            w_p += fit_antisym_binary(X_tr_p_norm, y_tr_p, C=C_v) / 3.0
            
        for r_u, r_v in va_pairs:
            feat = pair_antisym_v6(r_u, r_v, X_all_tr, oof_lr_avg, oof_mlp_avg, oof_gbt) / std_p.ravel()
            p_u_S = expit(np.dot(feat, w_p))
            oof_pair_probs[(r_u, r_v)] = p_u_S
            oof_pair_probs[(r_v, r_u)] = 1.0 - p_u_S
            
        for r_u, r_v, _, _ in cand_pairs_te:
            feat_te = pair_antisym_v6(r_u, r_v, X_all_te, test_lr_avg, test_mlp_avg, test_gbt) / std_p.ravel()
            p_u_S_te = expit(np.dot(feat_te, w_p))
            test_pair_probs[(r_u, r_v)] += p_u_S_te / 5.0
            
    for r_u, r_v, _, _ in cand_pairs_te:
        test_pair_probs[(r_v, r_u)] = 1.0 - test_pair_probs[(r_u, r_v)]
        
    X_meta_tr = np.hstack([
        np.ones((len(train), 1)),
        build_meta_features_v6(oof_lr_avg, oof_mlp_avg, oof_gbt, oof_pair_probs, X_all_tr, train_groups),
        addon_tr,
        addon_tr_v6
    ])
    X_meta_te = np.hstack([
        np.ones((len(test), 1)),
        build_meta_features_v6(test_lr_avg, test_mlp_avg, test_gbt, test_pair_probs, X_all_te, test_groups),
        addon_te,
        addon_te_v6
    ])
    
    oof_meta = np.zeros((len(train), 3))
    test_meta_preds = np.zeros((len(test), 3))
    
    for f in range(5):
        tr_m = (folds != f)
        va_m = (folds == f)
        mm = np.mean(X_meta_tr[tr_m, 1:], axis=0, keepdims=True)
        sm = np.std(X_meta_tr[tr_m, 1:], axis=0, keepdims=True) + 1e-5
        X_tr_m = X_meta_tr[tr_m].copy(); X_tr_m[:, 1:] = (X_tr_m[:, 1:] - mm) / sm
        X_va_m = X_meta_tr[va_m].copy(); X_va_m[:, 1:] = (X_va_m[:, 1:] - mm) / sm
        X_te_m = X_meta_te.copy(); X_te_m[:, 1:] = (X_te_m[:, 1:] - mm) / sm
        
        W_m = fit_logreg(X_tr_m, y_train[tr_m], C=0.12, maxiter=150)
        params_m = fit_mlp(X_tr_m[:, 1:], y_train[tr_m], n_hidden=28, l2_reg=8.0, seed=SEED + f, maxiter=100)
        
        p_va = 0.50 * softmax(X_va_m @ W_m, axis=1) + 0.50 * predict_proba_mlp(X_va_m[:, 1:], params_m)
        p_te = 0.50 * softmax(X_te_m @ W_m, axis=1) + 0.50 * predict_proba_mlp(X_te_m[:, 1:], params_m)
        
        oof_meta[va_m] = 0.50 * oof_blend1[va_m] + 0.50 * p_va
        test_meta_preds += (0.50 * test_blend1 + 0.50 * p_te) / 5.0
        
    oof_decoded = decode_post_groups(oof_meta, oof_pair_probs, train_groups, X_all_tr,
                                     fam2_same_pen=0.5, fam3_dup_pen=1.5, post_cap2_pen=8.0,
                                     pair_weight=0.05, post5_min1_pen=1.5)
    f1_final, f1s_final = macro_f1(y_train, oof_decoded)
    print(f"\n==========================================")
    print(f"ИТОГОВЫЙ 5-Fold GroupKFold OOF Macro-F1: {f1_final*100:.2f}")
    print(f"F1 по классам: contradicted={f1s_final[0]*100:.2f}, not_stated={f1s_final[1]*100:.2f}, supported={f1s_final[2]*100:.2f}")
    print(f"==========================================\n")
    
    test_decoded = decode_post_groups(test_meta_preds, test_pair_probs, test_groups, X_all_te,
                                      fam2_same_pen=0.5, fam3_dup_pen=1.5, post_cap2_pen=8.0,
                                      pair_weight=0.05, post5_min1_pen=1.5)
    sub = pd.DataFrame({
        "id": test["id"],
        "label": [ID2LABEL[i] for i in test_decoded]
    })
    
    out_dir = Path("/working_dir/c_033745ec251bf2a8/artifacts/file_generation/ttl=63d/output")
    if out_dir.exists():
        sub.to_csv(out_dir / "submission.csv", index=False)
        print(f"Сохранен файл: {out_dir / 'submission.csv'}")
    sub.to_csv("submission.csv", index=False)
    print("Сохранен файл: submission.csv")
    print("Распределение предсказанных классов на тесте:")
    print(sub["label"].value_counts())
    print(f"Общее время выполнения: {time.time() - t_start:.1f}с")


if __name__ == "__main__":
    main()