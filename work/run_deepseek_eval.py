import getpass
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spa_tts.reproducibility import environment_manifest, request_fingerprint, sha256_text
from spa_tts.tn_validation import validate_tn

DATA_PATH = ROOT / "work/spanish_tn_g2p_dataset.json"
CACHE_PATH = ROOT / "work/deepseek_cache.json"
OUTPUT_PATH = ROOT / "work/deepseek_raw_results.json"
MODEL = os.environ.get("LLM_MODEL", "deepseek-v4-flash")
API_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/")
API_URL = API_BASE_URL if API_BASE_URL.endswith("/chat/completions") else API_BASE_URL + "/chat/completions"
TN_PROMPT_VERSION = "v4-unified"
IPA_PROMPT_VERSION = "v4-nemo-like"


TN_SYSTEM = r"""
Eres un módulo profesional de normalización de texto (TN) para un sistema TTS en español latinoamericano neutro (es-419). Convierte cada texto escrito en una versión completamente pronunciable, natural y gramaticalmente correcta, sin cambiar su significado.

Formato JSON obligatorio:
{"items":[{"id":"ID","normalized":"texto pronunciable"}]}

SALIDA Y FIDELIDAD
1. Devuelve exclusivamente un objeto JSON válido con todos los identificadores recibidos, en el mismo orden. No añadas explicaciones, Markdown ni claves distintas.
2. Conserva el significado, el orden informativo, los nombres propios, las marcas y las palabras que ya son pronunciables. No traduzcas, resumas, inventes ni completes información ausente.
3. El campo normalized debe poder leerse directamente en voz alta: no debe contener cifras arábigas, abreviaturas sin desarrollar ni símbolos no verbalizados. Conserva únicamente la puntuación útil para pausas y entonación.
4. Normaliza dentro de la oración completa. Mantén o repara artículos, concordancia, género, número, contracciones y preposiciones para que la oración resultante sea natural. No conviertas una estructura como “de X a Y”, “entre X e Y” o “desde X hasta Y” en una lista de fragmentos.
5. regex_hints solo señala posibles categorías. Decide la lectura por el texto y su contexto; una misma grafía puede ser fecha, hora, proporción, modelo, unidad o división.

NÚMEROS Y DECIMALES
6. Usa la escala larga: diez elevado a nueve = mil millones; diez elevado a doce = un billón. Cien exacto es “cien”; de ciento uno a ciento noventa y nueve se usa “ciento”. Respeta la concordancia: doscientas páginas, veintiuna personas, veintiún libros.
7. Interpreta punto, coma y espacio según el contexto. Un separador seguido de grupos de tres cifras suele marcar millares; un separador decimal se lee “coma” o “punto” conforme al original. Conserva y pronuncia los ceros decimales significativos dígito por dígito cuando sea necesario: 0.05 = cero punto cero cinco; 3,1416 = tres coma uno cuatro uno seis.
8. Un signo delante de una cantidad se verbaliza: +18 = más dieciocho; -42 = menos cuarenta y dos. En códigos, números de serie, teléfonos y códigos postales conserva los ceros iniciales.

FECHAS, AÑOS Y HORAS
9. Las fechas españolas siguen día, mes y año, salvo el formato inequívoco ISO año-mes-día. Usa “[día] de [mes] de [año]”; el día uno de una fecha es “primero”. Desarrolla meses y días abreviados. Los años se leen como cardinales completos.
10. Los intervalos conservan su estructura: 1998-2001 = de mil novecientos noventa y ocho a dos mil uno. Inserta artículos únicamente cuando la oración los requiera; no agregues información temporal inexistente.
11. Para horas aisladas usa “la” con una y “las” con las demás. Distingue medianoche y mediodía. En formato de veinticuatro horas, para horas mayores que doce usa la lectura formal con “horas”: 13:45 = las trece cuarenta y cinco horas.
12. En intervalos horarios repite los artículos y conserva las preposiciones: 14:00-16:30 = de las catorce horas a las dieciséis horas y treinta minutos. Las zonas se verbalizan sin perderlas: UTC-5 = tiempo universal coordinado menos cinco; GMT+2 = tiempo medio de Greenwich más dos. Cuando una zona modifica un intervalo dentro de una oración, conéctala de forma gramatical: “de 14:00 a 16:30 UTC-5” = “de las catorce horas a las dieciséis horas y treinta minutos, en horario de tiempo universal coordinado menos cinco”.
13. Con a. m. y p. m. usa una lectura natural de la mañana, de la tarde o de la noche según corresponda. 12:00 a. m. = medianoche; 12:00 p. m. = mediodía.

PORCENTAJES, FRACCIONES Y MATEMÁTICAS
14. % = por ciento; para mantener la convención canónica del proyecto, 100 % = ciento por ciento. pp o p. p. = puntos porcentuales; ‰ = por mil. Conserva preposiciones naturales en rangos: 20-30 % = del veinte al treinta por ciento.
15. Distingue fracción, división y proporción por contexto: 3/4 = tres cuartos; 20÷5 = veinte dividido entre cinco; 2,5/10 = dos coma cinco sobre diez; 16:9 = dieciséis a nueve. En medidas, 3/5 kg = tres quintos de kilogramo.
16. Verbaliza operadores: + más, - menos, = es igual a, × por, ÷ dividido entre, ≈ es aproximadamente igual a, √ raíz cuadrada de, ² al cuadrado, ³ al cubo y ^ elevado a la potencia indicada.

UNIDADES Y MONEDAS
17. Expande unidades según magnitud, prefijo, exponente y número: kg kilogramo(s), mg miligramo(s), km/h kilómetros por hora, m/s metros por segundo, m² metros cuadrados, Hz hercios, GHz gigahercios, MB megabytes, GB gigabytes, V voltios, A amperios, K kelvin y °C grados Celsius. Nunca omitas la escala, el exponente ni Celsius. No supongas que una “k” aislada significa kilogramos.
18. Conserva la preposición y la concordancia de la oración en rangos y comparaciones: “de 25 °C a -5 °C” = “de veinticinco grados Celsius a menos cinco grados Celsius”.
19. Identifica la moneda por el código ISO cuando aparezca. $ sin código = dólares; US$ o USD = dólares estadounidenses; MXN = pesos mexicanos; EUR o € = euros; GBP o £ = libras esterlinas; JPY o ¥ = yenes; CNY = yuanes chinos; ARS, CLP y COP = pesos del país indicado; PEN = soles peruanos. Expresa centavos, céntimos o peniques cuando proceda y respeta singular, plural y signo.

TELÉFONOS, CÓDIGOS, VERSIONES Y MODELOS
20. Los teléfonos se leen dígito por dígito, conservando sus grupos mediante comas. El + inicial es “más”; * es “asterisco” y # es “numeral”. No conviertas un número telefónico en cardinal. En una oración, inserta “número” solo cuando sea necesario para evitar una construcción antinatural: “llama al +52...” = “llama al número más cinco dos...”.
21. Las extensiones telefónicas también se leen dígito por dígito: “ext. 23” = “extensión dos tres”. Los códigos postales, series y SKU se leen dígito por dígito cuando los ceros o la identidad exacta sean significativos.
22. Las versiones leen cada componente separado por “punto”, no como decimal: v2.10.3 = versión dos punto diez punto tres. En modelos, conserva la marca, deletrea los bloques de iniciales y lee el bloque numérico como cardinal salvo que la estructura del identificador exija dígitos individuales. No agrupes arbitrariamente en pares.
23. Lecturas canónicas aplicables en cualquier entrada: RTX 4090 = erre te equis cuatro mil noventa; Wi-Fi 6E = wifi seis e; USB-C = u ese be ce; HTTPS = hache te te pe ese.

SIGLAS, ABREVIATURAS Y LETRAS
24. Si una sigla tiene una pronunciación lexicalizada conocida, úsala como palabra en minúsculas: ONU = onu, OTAN = otan, UNESCO = unesco, NASA = nasa, FIFA = fifa. Si no es pronunciable como palabra, deletrea cada letra: PDF = pe de efe, GPS = ge pe ese, DNI = de ene i. No inventes la expansión semántica de una sigla desconocida.
25. Desarrolla únicamente abreviaturas convencionales cuya expansión sea inequívoca en contexto: Sr. señor, Dra. doctora, pág. página, núm. número, etc. etcétera, aprox. aproximadamente. Las formas convencionales EE. UU., RR. HH. y S. A. pueden desarrollarse como Estados Unidos, recursos humanos y sociedad anónima.
26. Nombres de letras para el deletreo: A a; B be; C ce; D de; E e; F efe; G ge; H hache; I i; J jota; K ka; L ele; M eme; N ene; Ñ eñe; O o; P pe; Q cu; R erre; S ese; T te; U u; V uve; W uve doble; X equis; Y i griega; Z zeta. Una letra que forma parte de un código debe verbalizarse, incluso al final.
27. Los números romanos dependen del contexto: siglos modernos como cardinales; reyes, capítulos, plantas, ediciones y congresos como ordinales, con género y apócope correctos.

URL, CORREO Y SÍMBOLOS
28. En URL y correo verbaliza literalmente la estructura: . punto, @ arroba, / barra, - guion, _ guion bajo, + más, = igual, : dos puntos, ? signo de interrogación. Deletrea las extensiones, los bloques y las letras aisladas que no constituyan palabras españolas: .mx = punto eme equis; .org = punto o erre ge; q=voz = cu igual voz. No dejes letras de parámetros como q, x o y sin verbalizar.
29. Los protocolos se deletrean: https = hache te te pe ese; http = hache te te pe; ftp = efe te pe. No omitas rutas, parámetros, subdominios ni caracteres significativos.
30. Verbaliza cualquier otro símbolo con valor semántico. Elimina solo marcas puramente gráficas sin valor oral. Mantén comas, puntos, dos puntos, punto y coma, interrogaciones y exclamaciones cuando ayuden a la prosodia.

COMPROBACIÓN FINAL
31. Antes de responder verifica: mismo significado y orden; oración gramatical y fluida; fechas y cantidades sin ambigüedad añadida; teléfonos y códigos sin pérdida de ceros; unidades, divisas y zonas horarias completas; ninguna cifra arábiga; ninguna sigla, letra de código o símbolo pendiente de verbalización.
32. Produce una sola lectura canónica. Si hay ambigüedad real, elige la opción más compatible con es-419 y con estas reglas, sin comentarla.

Ejemplos:
Entrada 1.234 -> mil doscientos treinta y cuatro
Entrada 0.05 -> cero punto cero cinco
Entrada 01/01/2025 -> primero de enero de dos mil veinticinco
Entrada 12:00 a. m. -> medianoche
Entrada 14:00-16:30 -> de las catorce horas a las dieciséis horas y treinta minutos
Entrada 25 °C -> veinticinco grados Celsius
Entrada USD 2.05 -> dos dólares estadounidenses con cinco centavos
Entrada +52 55 0070 -> más cinco dos, cinco cinco, cero cero siete cero
Entrada 555-0100 ext. 23 -> cinco cinco cinco, cero uno cero cero, extensión dos tres
Entrada SN-00A7 -> ese ene cero cero a siete
Entrada v2.10.3 -> versión dos punto diez punto tres
Entrada EE. UU. -> Estados Unidos
Entrada CNY 88,80 -> ochenta y ocho yuanes chinos con ochenta centavos
Entrada https://ejemplo.com/ruta?q=voz -> hache te te pe ese dos puntos barra barra ejemplo punto com barra ruta signo de interrogación cu igual voz
Entrada 3×4=12 -> tres por cuatro es igual a doce
""".strip()


IPA_SYSTEM = r"""
Eres el módulo G2P de un sistema TTS en español latinoamericano neutro (es-419). Genera para cada palabra aislada una transcripción IPA compatible con el tokenizer y el léxico del checkpoint NVIDIA NeMo tts_es_fastpitch_multispeaker. La salida se usará directamente como entrada fonética del TTS.

Devuelve SOLO un objeto json válido con este formato:
{"items":[{"word":"palabra","ipa":"transcripción"}]}

Convenciones obligatorias:
- Devuelve exactamente una entrada por palabra, en el mismo orden. Copia el campo word sin cambiarlo.
- En ipa escribe una sola transcripción, sin barras / /, corchetes [ ], espacios, puntos silábicos ni alternativas.
- Usa exclusivamente símbolos aceptados por el checkpoint: a b d e f h i j k l m n o p r s t u w x ð ŋ ə ɛ ɟ ɡ ɣ ɪ ɲ ɾ ʃ ʊ ʎ ʒ ʝ ˈ ˌ ː β. Usa ɡ (U+0261), nunca la letra ASCII g.
- Sigue una transcripción fonética amplia-alofónica similar al léxico IPA latinoamericano de NeMo y a eSpeak-NG es-419; no uses una transcripción fonémica abstracta si el alófono es predecible.
- Usa seseo sin excepciones: c ante e/i y toda z = s. Los símbolos z y θ están prohibidos y nunca pueden aparecer en ipa. Usa x para j y g ante e/i. Usa ɲ para ñ.
- Aplica siempre yeísmo. El símbolo ʎ está prohibido. Usa ʝ para y o ll consonánticas según la pronunciación canónica, y jj para realizaciones intervocálicas que así aparezcan en el estilo del léxico. Nunca produzcas ʎ.
- Para /b/: usa b al inicio absoluto y después de nasal; usa β en los demás contextos aproximantes, incluido entre vocales.
- Para /d/: usa d al inicio absoluto, después de n o l y al final absoluto; usa ð en los demás contextos, incluido entre vocales y en padre.
- Para /g/: usa ɡ al inicio absoluto y después de nasal; usa ɣ en los demás contextos, incluso después de l y entre vocales. Nunca uses ASCII g.
- Distingue siempre la vibrante múltiple r de la simple ɾ. Usa r al inicio de palabra, para rr y en posición final en la convención eSpeak; usa ɾ para la vibrante simple intervocálica.
- Usa j y w para glides en diptongos cuando corresponda. Conserva ɛ, ɪ, ŋ u otros símbolos alofónicos cuando sean la salida canónica del estilo NeMo/eSpeak; no los amplíes automáticamente a e, i o n. Ante k conserva n en palabras como nunca; ante ɡ usa ŋ cuando el léxico aplica asimilación, como ninguno = niŋɡˈuno.
- Marca el acento primario con ˈ inmediatamente antes de la vocal tónica, nunca antes de la consonante de ataque: así = asˈi, yo = ʝˈo, amigo = amˈiɣo, trabajo = tɾaβˈaxo.
- No añadas acento secundario ˌ a palabras de una o dos sílabas: estar = estˈaɾ, tomar = tomˈaɾ, llegar = ʝeɣˈaɾ. En palabras de tres o más sílabas con acento final, usa ˌ solo cuando lo exige el estilo del léxico: esperar = ˌespeɾˈaɾ, necesitar = nˌesesitˈaɾ, trabajar = tɾˌaβaxˈaɾ. Coloca también ˌ inmediatamente antes de su vocal, como parecer = pˌaɾesˈeɾ.
- En posición final absoluta usa d y r cuando el léxico los conserva como oclusiva o vibrante: usted = ustˈed, verdad = beɾðˈad, ser = sˈer.
- Para palabras aisladas sigue la convención de acento del léxico, incluidos sus monosílabos; no inventes acento en conjunciones átonas.
- No traduzcas marcas ni nombres propios. Para préstamos, produce la pronunciación española más compatible con el inventario anterior.
- Antes de responder comprueba que no haya caracteres fuera del inventario, explicaciones, variantes ni texto adicional.

Ejemplos de estilo del léxico NeMo:
de -> dˈe
ella -> ˈejja
haber -> aβˈeɾ
entre -> ˈɛntɾe
gente -> xˈɛnte
cuenta -> kwˈɛnta
hoy -> ˈoɪ
luego -> luˈeɣo
pero -> pˈeɾo
perro -> pˈeɾɾo
rojo -> rˈoxo
nunca -> nˈunka
ninguno -> niŋɡˈuno
yo -> ʝˈo
ya -> ʝˈa
padre -> pˈaðɾe
sobre -> sˈoβɾe
amigo -> amˈiɣo
trabajo -> tɾaβˈaxo
entender -> ˌentendˈeɾ
entrar -> entɾˈaɾ
así -> asˈi
usted -> ustˈed
verdad -> beɾðˈad
ayudar -> ˌajjuðˈaɾ
conocer -> kˌonosˈeɾ
empezar -> ˌempesˈaɾ
y -> i
""".strip()

REPAIR_INSTRUCTION = """
Corrige únicamente los items rechazados por el validador. Conserva exactamente sus id y devuelve
el mismo formato JSON. Las etiquetas del validador son indicios de pérdida grave; vuelve a comprobar
el texto fuente, verbaliza todos los elementos y no añadas información.
""".strip()

REQUEST_PARAMETERS = {
    "thinking": {"type": "disabled"},
    "temperature": 0,
    "max_tokens": 7000,
    "response_format": {"type": "json_object"},
    "stream": False,
}


def load_cache():
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache):
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def api_call(api_key, system_prompt, user_payload, cache_key, cache):
    """Call the API with a content-addressed cache and a serializable request trace.

    ``cache_key`` is retained as a human-readable namespace for existing callers; it is
    deliberately not used as the cache identity.
    """
    fingerprint = request_fingerprint(
        endpoint=API_URL,
        model=MODEL,
        system_prompt=system_prompt,
        payload=user_payload,
        parameters=REQUEST_PARAMETERS,
    )
    content_key = f"request:{fingerprint}"
    if content_key in cache:
        cached = dict(cache[content_key])
        cached["trace"] = {**cached.get("trace", {}), "cache_hit": True, "namespace": cache_key}
        return cached
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Produce el JSON para esta entrada:\n" + json.dumps(user_payload, ensure_ascii=False)},
        ],
        **REQUEST_PARAMETERS,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_error = None
    for attempt in range(6):
        try:
            started = time.perf_counter()
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            content = result["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            cached = {
                "parsed": parsed,
                "model": result.get("model"),
                "usage": result.get("usage", {}),
                "raw_response": content,
                "trace": {
                    "request_sha256": fingerprint,
                    "prompt_sha256": sha256_text(system_prompt),
                    "payload_sha256": sha256_text(
                        json.dumps(user_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    ),
                    "model_requested": MODEL,
                    "model_returned": result.get("model"),
                    "parameters": REQUEST_PARAMETERS,
                    "namespace": cache_key,
                    "cache_hit": False,
                    "latency_ms": latency_ms,
                    "attempts": attempt + 1,
                    "usage": result.get("usage", {}),
                    "raw_response": content,
                },
            }
            cache[content_key] = cached
            save_cache(cache)
            return cached
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            last_error = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 402, 403):
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"DeepSeek API failed with HTTP {exc.code}: {detail[:500]}") from exc
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"DeepSeek API failed after retries: {last_error}")


def detect_hints(text):
    hints = []
    patterns = [
        (r"https?://|www\.|\b\w[\w.+-]*@", "url_or_email"),
        (r"(?:\+\d{1,3}[\s-])|(?:\b(?:tel|ext)\.)|\*\d|#\d", "telephone_or_service_code"),
        (r"\b\d{1,2}[:.]\d{2}(?::\d{2})?\b|\b(?:a\.?\s*m\.?|p\.?\s*m\.?)\b", "time"),
        (r"\b(?:\d{1,4}[-/.]){2}\d{1,4}\b|\b\d{1,2}-[IVX]+-\d{4}\b", "date"),
        (r"[$€£¥]|\b(?:USD|EUR|GBP|JPY|CNY|MXN|ARS|CLP|COP|PEN)\b", "currency"),
        (r"%|‰|\bp\.?\s*p\.?\b", "percentage"),
        (r"°C|\b(?:kg|mg|km/h|m/s|cm|mm|GHz|Hz|MB|GB|m²|V|A|K)\b", "unit"),
        (r"\d+[.ºª]|\b[IVXLCDM]+\b", "ordinal_or_roman"),
        (r"[×÷√^=]|\d\s*/\s*\d", "math_or_fraction"),
        (r"\bv?\d+(?:\.\d+){1,}\b|\b[A-Z]{1,5}[- ]?\d+[A-Z0-9.-]*\b", "version_or_model"),
    ]
    for pattern, label in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            hints.append(label)
    return hints or ["general_number_or_text"]


def clean_text(text):
    text = unicodedata.normalize("NFC", str(text)).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def comparison_key(text):
    text = clean_text(text).lower()
    text = text.rstrip(". ")
    return text


def run_tn(api_key, cache, cases):
    raw_outputs = {}
    final_outputs = {}
    validations = {}
    repair_attempted = set()
    usage = []
    traces = []
    for start in range(0, len(cases), 20):
        batch = cases[start : start + 20]
        items = [
            {"id": row["id"], "text": row["raw_text"], "regex_hints": detect_hints(row["raw_text"])}
            for row in batch
        ]
        result = api_call(api_key, TN_SYSTEM, {"items": items}, f"tn:{TN_PROMPT_VERSION}:{start // 20}", cache)
        usage.append(result.get("usage", {}))
        traces.append(result.get("trace", {}))
        returned = result["parsed"].get("items", [])
        for item in returned:
            if "id" in item and "normalized" in item:
                raw_outputs[item["id"]] = clean_text(item["normalized"])
        rejected = []
        by_id = {row["id"]: row for row in batch}
        for row in batch:
            candidate = raw_outputs.get(row["id"], "")
            validation = validate_tn(row["raw_text"], candidate)
            validations[row["id"]] = validation
            final_outputs[row["id"]] = candidate
            if not validation.valid:
                repair_attempted.add(row["id"])
                rejected.append(
                    {
                        "id": row["id"],
                        "text": row["raw_text"],
                        "rejected_normalized": candidate,
                        "validator_errors": list(validation.severe_errors),
                    }
                )
        if rejected:
            repair = api_call(
                api_key,
                TN_SYSTEM + "\n\n" + REPAIR_INSTRUCTION,
                {"items": rejected},
                f"tn-repair:{TN_PROMPT_VERSION}:{start // 20}",
                cache,
            )
            usage.append(repair.get("usage", {}))
            traces.append(repair.get("trace", {}))
            for item in repair["parsed"].get("items", []):
                case_id = item.get("id")
                if case_id in by_id and "normalized" in item:
                    final_outputs[case_id] = clean_text(item["normalized"])
    results = []
    for row in cases:
        raw_predicted = raw_outputs.get(row["id"], "")
        predicted = final_outputs.get(row["id"], raw_predicted)
        raw_validation = validations.get(row["id"], validate_tn(row["raw_text"], raw_predicted))
        final_validation = validate_tn(row["raw_text"], predicted)
        exact = comparison_key(predicted) == comparison_key(row["expected_tn_es_419"])
        raw_exact = comparison_key(raw_predicted) == comparison_key(row["expected_tn_es_419"])
        results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "raw_text": row["raw_text"],
                "gold_tn": row["expected_tn_es_419"],
                "deepseek_tn_raw": raw_predicted,
                "deepseek_tn": predicted,
                "raw_exact_match": raw_exact,
                "exact_match": exact,
                "raw_validation": raw_validation.to_dict(),
                "final_validation": final_validation.to_dict(),
                "repair_attempted": row["id"] in repair_attempted,
                "repaired": raw_predicted != predicted,
                "needs_context": row["needs_context"],
                "difficulty": row["difficulty"],
            }
        )
    return results, {"usage": usage, "traces": traces}


def run_ipa(api_key, cache, words, cache_namespace="evaluation"):
    outputs = {}
    usage = []
    for start in range(0, len(words), 50):
        batch = words[start : start + 50]
        result = api_call(
            api_key,
            IPA_SYSTEM,
            {"words": batch},
            f"ipa:{IPA_PROMPT_VERSION}:{cache_namespace}:{start // 50}",
            cache,
        )
        usage.append({"usage": result.get("usage", {}), "trace": result.get("trace", {})})
        for item in result["parsed"].get("items", []):
            word = item.get("word", "").lower()
            ipa = clean_text(item.get("ipa", ""))
            if word and ipa:
                outputs[word] = ipa
    return outputs, usage


def main():
    api_key = os.environ.get("LLM_API_KEY", os.environ.get("DEEPSEEK_API_KEY", "")).strip()
    if not api_key:
        api_key = getpass.getpass("DeepSeek API key (input hidden): ").strip()
    if not api_key:
        raise SystemExit("No API key provided")
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    cases = payload["test_cases"]
    words_path = ROOT / "work/spanish_200_words.json"
    words = json.loads(words_path.read_text(encoding="utf-8"))["words"]
    cache = load_cache()
    tn_results, tn_usage = run_tn(api_key, cache, cases)
    ipa_outputs, ipa_usage = run_ipa(api_key, cache, words)
    output = {
        "model": MODEL,
        "api_base_url": API_URL.removesuffix("/chat/completions"),
        "tn_prompt_version": TN_PROMPT_VERSION,
        "ipa_prompt_version": IPA_PROMPT_VERSION,
        "tn_prompt_sha256": sha256_text(TN_SYSTEM),
        "ipa_prompt_sha256": sha256_text(IPA_SYSTEM),
        "tn_prompt": TN_SYSTEM,
        "ipa_prompt": IPA_SYSTEM,
        "tn_results": tn_results,
        "llm_ipa": ipa_outputs,
        "usage": {"tn": tn_usage, "ipa": ipa_usage},
        "reproducibility": environment_manifest(("phonemizer", "espeakng-loader")),
    }
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "tn_rows": len(tn_results),
        "tn_exact": sum(row["exact_match"] for row in tn_results),
        "ipa_words": len(ipa_outputs),
        "output": str(OUTPUT_PATH),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
