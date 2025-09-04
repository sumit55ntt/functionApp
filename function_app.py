# function_app.py  (Python v2 programming model)
import json
import azure.functions as func
import re
import azure.functions as func

# --- heavy libs loaded once per worker (cold start) ---
import nltk
from nltk.corpus import words as nltk_words
import spacy


app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)



# Ensure NLTK "words" corpus is present (download once if missing)
try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words', quiet=True)

EN_VOCAB = set(w.lower() for w in nltk_words.words())

VALID_PUNCT = {".", ",", "?", "!", ";", ":"}
ASCII_WORD_PATTERN = re.compile(r"^[A-Za-z]+$")

# Load spaCy pipeline once per worker
NLP = spacy.load("en_core_web_sm")


def clean_text(text: str) -> str:
    """
    Clean a text input for multiclass classification:
    - Tag <URL>, <EMAIL>, <NAME>
    - Replace words not in English vocab or non-ASCII with <NONENGLISH>
    - Drop emojis/symbols/digits
    - Preserve sentence punctuation when between words
    """
    if not text:
        return ""

    doc = NLP(text)
    out = []

    for i, tok in enumerate(doc):
        t = tok.text
        ws = tok.whitespace_

        # Drop non-ASCII tokens (emojis etc.)
        if not tok.is_ascii:
            continue

        # Tag URLs/emails
        if tok.like_url:
            out.append("<URL>" + ws)
            continue
        if tok.like_email:
            out.append("<EMAIL>" + ws)
            continue

        # Tag person names
        if tok.ent_type_ == "PERSON":
            out.append("<NAME>" + ws)
            continue

        # Keep only sentence punctuation when between words
        if tok.is_punct:
            if (
                t in VALID_PUNCT and
                i > 0 and doc[i - 1].is_alpha and
                i < len(doc) - 1 and doc[i + 1].is_alpha
            ):
                out.append(t + ws)
            continue

        # Words: ASCII alpha + in English vocab => keep; else tag
        if tok.is_alpha:
            if ASCII_WORD_PATTERN.match(t) and t.lower() in EN_VOCAB:
                out.append(t + ws)
            else:
                out.append("<NONENGLISH>" + ws)
            continue

        # Drop digits/symbols/others
        continue

    return "".join(out)


@app.function_name(name="cleanText")
@app.route(route="cleanText", methods=["POST"])
def cleanText(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()
    except ValueError:
        return func.HttpResponse("Invalid JSON", status_code=400)

    text = body.get("text", "")
    try:
        cleanText = clean_text(text)
        # echo back to prove it works
        return func.HttpResponse(
            json.dumps({"clean_text": cleanText}),
            mimetype="application/json",
            status_code=200
            )
    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=400
        )

