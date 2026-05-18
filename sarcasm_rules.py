import re

POSITIVE_OVERRIDE_PATTERNS = [
    r"^(большое\s+)?спасибо[!.]*$",
    r"^спасибо\s+больш\w*[!.]*$",
    r"^огромное\s+спасибо[!.]*$",
    r"^благодар\w+[!.]*$",
    r"^спасибо\s+вам[!.]*$",
    r"^спасибо\s+за\s+помощ\w+[!.]*$",
    r"^спасибо\s+за\s+работ\w+[!.]*$",
    r"^спасибо\s+за\s+быстр\w+[!.]*$",
    r"^молодц\w+[!.]*$",
    r"^умниц\w+[!.]*$",
    r"^отличн\w+[!.!?\s]*$",
    r"^отличная\s+работа[!.!?\s]*$",
    r"^великолепн\w+[!.]*$",
    r"^замечательн\w+[!.]*$",
    r"^прекрасн\w+[!.]*$",
    r"^шикарн\w+[!.]*$",
    r"^классн\w+[!.]*$",
    r"^супер[!.]*$",
    r"^хорош\w+[!.]*$",
    r"^всё\s+прекрасно[!.]*$",
    r"^всё\s+(хорошо|отлично|замечательно|работает)[!.]*$",
    r"^всё\s+работает[!.,\s]*спасибо[!.]*$",
    r"^проблема\s+решена[!.]*$",
    r"^вопрос\s+решён[!.]*$",
    r"^всё\s+починили[!.]*$",
]

POSITIVE_PATTERNS = [
    r"хорош\w*",
    r"отличн\w*",
    r"прекрасн\w*",
    r"идеальн\w*",
    r"лучше?\w*",
    r"замечательн\w*",
    r"классн\w*",
    r"супер",
    r"великолепн\w*",
    r"шикарн\w*",
    r"стара\w+",
    r"молодц\w*",
    r"умниц\w*",
    r"пытают\w*",
]

NEGATIVE_PATTERNS = [
    r"не\s+\w*работ\w*",
    r"ничего\s+не\s+\w*работ\w*",
    r"не\s+груз\w*",
    r"не\s+отвеча\w*",
    r"не\s+открыва\w*",
    r"не\s+запуска\w*",
    r"сломал\w*",
    r"упал\w*",
    r"пада\w*",
    r"вылета\w*",
    r"тормоз\w*",
    r"лага\w*",
    r"ошибк\w*",
    r"баг\w*",
    r"глюч\w*",
    r"нет\s+сил",
    r"сил\w*\s+нет",
    r"нет\s+результат\w*",
    r"нет\s+смысл\w*",
    r"нет\s+помощ\w*",
    r"толк\w*\s+нет",
    r"нет\s+толк\w*",
    r"безрезультатн\w*",
    r"бесполезн\w*",
    r"впустую",
    r"зря",
    r"ничего\s+не\s+(делают|делает|меняет|работает)",
    r"не\s+помогл\w*",
    r"не\s+реша\w*",
    r"игнорир\w*",
    r"бросил\w*",
    r"забыл\w*\s+про",
    r"недоступ\w*",
    r"не\s+решен\w*",
    r"не\s+исправл\w*",
    r"идиот\w*",
    r"отвратительн\w+\s+(сервис|обслужив|качеств|работ|поддержк)",
    r"безобразн\w+\s+\w+",
    r"позорн\w+\s+\w+",
    r"не\s+поддержива\w*",
    r"не\s+прогружа\w*",
    r"всё\s+лага\w*",
]

LATENT_NEGATIVE = [
    r"не\s+работает",
    r"невозможно\s+\w+",
    r"не\s+могу\s+\w+",
    r"лежит",
    r"молчат",
    r"лага[ею]т\s+и",
    r"всё\s+лага[ею]т",
    r"не\s+прогружа\w*",
    r"не\s+поддержива\w*",
    r"одни\s+идиот\w*",
    r"одни\s+дибил\w*",
    r"одни\s+кретин\w*",
    r"каждый\s+раз\s+(ломает|падает|глючит|виснет|вылета|не\s+работ)",
    r"одно\s+и\s+то\s+же\s+\w*(глюк|баг|ошибк|проблем)",
    r"(это|полный|настоящий|просто)\s+ужас\b",
    r"(это|полное|настоящее)\s+безобраз\w+",
    r"(это|полный|настоящий)\s+позор\b",
    r"(это|полное)\s+отврат\w+",
    r"отвратительн\w+\s+(сервис|обслужив|качеств|работ|поддержк)",
]

CONTRAST_PATTERNS = [
    r"(лучше|лучший|отлично|прекрасно).{1,60}(хуже|плохо|вред|страда)",
    r"(делаете|сделали).{1,30}(хуже|вред|боль)",
    r"лучше\s+всех.+хуже",
    r"помогаете.+вред",
]

CONCESSIVE_CONTRAST_PATTERNS = [
    r"(только|но)\s+(жалко|жаль|обидно|досадно)",
    r"(стара\w+|пытают\w+|хотят).{0,50}(нет|впустую|зря|безрезультатн\w*)",
    r"изо\s+всех\s+сил.{0,50}(нет|не\s+\w+|впустую|зря|безрезультатн\w*)",
    r"(делают|делает).{0,30}(нет\s+результат\w*|никак|безрезультатн\w*)",
    r"хотел\w*\s+как\s+лучше",
    r"(молодц\w+|умниц\w+).{0,25}(но|однако|только|зато).{0,50}(нет|не\s+\w|плох\w*|хуж\w*)",
    r"(стара\w+|пытают\w+).{0,35}(сил|ресурс\w*|возможност\w*|времен\w*).{0,20}нет",
    r"(старан\w+|усили\w+|попытк\w+).{0,50}(ни\s+к\s+чему|безрезультат\w*|впустую|зря|не\s+помог\w*)",
]

IRONIC_PATTERNS = [
    r"как\s+обычн\w*",
    r"ну\s+конечн\w*",
    r"всё\s+как\s+всегда",
    r"лучше\s+и\s+не\s+бывает",
    r"снова\s+\w*не\s+работ\w*",
]

IRONIC_WITH_NEG_PATTERNS = [
    r"спасибо\s+больш\w*",
    r"отличная\s+работа",
    r"просто\s+супер",
    r"очень\s+удобн\w*",
    r"всё\s+прекрасно",
    r"спасибо,\s*очень\s+помогл\w*",
    r"всё\s+как\s+всегда",
]

#Усилители
INTENSIFIERS = [
    r"просто",
    r"реально",
    r"вообще",
    r"совсем",
    r"опять",
    r"снова",
    r"как\s+всегда",
]

# Вспомогательные функции
def _match_any(patterns: list, text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def positive_is_certain(text: str) -> bool:
    t = text.strip().lower()
    t_clean = re.sub(r"[!.,\s]+$", "", t).strip()

    for p in POSITIVE_OVERRIDE_PATTERNS:
        if re.search(p, t_clean):
            if not _match_any(NEGATIVE_PATTERNS, t) and \
                    not _match_any(LATENT_NEGATIVE, t) and \
                    not _match_any(CONCESSIVE_CONTRAST_PATTERNS, t):
                return True

    words = t_clean.split()
    if len(words) <= 4:
        has_pos = _match_any(POSITIVE_PATTERNS, t)
        has_neg = _match_any(NEGATIVE_PATTERNS, t) or \
                  _match_any(LATENT_NEGATIVE, t) or \
                  _match_any(CONCESSIVE_CONTRAST_PATTERNS, t)
        if has_pos and not has_neg:
            return True

    return False


def latent_negative_override(text: str) -> bool:
    t = text.lower()
    return _match_any(LATENT_NEGATIVE, t)


def has_positive(text: str) -> bool:
    return _match_any(POSITIVE_PATTERNS, text)


def has_negative(text: str) -> bool:
    return _match_any(NEGATIVE_PATTERNS, text)

# Основная функция
def sarcasm_is_triggered(text: str) -> bool:
    t = text.lower()

    if positive_is_certain(t):
        return False

    for p in CONTRAST_PATTERNS:
        if re.search(p, t):
            return True

    for p in CONCESSIVE_CONTRAST_PATTERNS:
        if re.search(p, t):
            return True

    has_pos = _match_any(POSITIVE_PATTERNS, t)
    has_neg = _match_any(NEGATIVE_PATTERNS, t)
    has_latent = _match_any(LATENT_NEGATIVE, t)
    has_any_neg = has_neg or has_latent
    has_irony = _match_any(IRONIC_PATTERNS, t)
    has_irony_ctx = _match_any(IRONIC_WITH_NEG_PATTERNS, t)

    if has_pos and has_neg and len(t.split()) >= 4:
        return True

    if has_irony and has_any_neg:
        return True

    if has_irony_ctx and has_any_neg:
        return True

    if has_irony and not has_pos and has_any_neg:
        return True

    return False