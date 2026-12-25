"""Text cleaning shared by training and serving, so both see identical input."""
import re
import unicodedata

URL = re.compile(
    r"(?:https?://|www\.)\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*"
    r"\.(?:com|net|org|gg|io|xyz|ru|site|shop|co|me|link|example)\b(?:/\S*)?",
    re.I,
)
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))  # fancy fonts -> plain letters
    text = INVISIBLE.sub("", text)
    text = text.replace("[SEPA]", " ")  # CONDA's marker for joined messages
    # Hide the actual address: the model must not memorise our made-up domains.
    text = URL.sub(" urltoken ", text)
    text = re.sub(r"(.)\1{3,}", r"\1\1\1", text.lower())  # noooooob -> nooob
    return re.sub(r"\s+", " ", text).strip()
