"""Keyword definitions and mappings used by the analysis and chart."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TermDefinition:
    """A dictionary term and its explicit matching behavior.

    ``prefix=True`` means that Unicode word characters may follow the last token;
    this is useful for intentional stems such as ``vulnerabilit``. ``suffixes``
    accepts only named endings for complete words. Exact matching is the default,
    so short terms such as ``gdp`` do not accidentally match ``gdpr``.
    """

    label: str
    prefix: bool = False
    suffixes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("Term labels cannot be blank")
        if self.prefix and self.suffixes:
            raise ValueError("A term cannot combine prefix and suffix matching")
        if any(not suffix or suffix.isspace() for suffix in self.suffixes):
            raise ValueError("Allowed suffixes cannot be blank")
        if len(self.suffixes) != len(set(self.suffixes)):
            raise ValueError("Allowed suffixes cannot contain duplicates")

    @property
    def match_mode(self) -> str:
        if self.prefix:
            return "prefix"
        if self.suffixes:
            return "exact + " + "/".join(self.suffixes)
        return "exact"


TermDictionary = Mapping[str, Sequence[TermDefinition]]


def exact(label: str) -> TermDefinition:
    return TermDefinition(label)


def prefix(label: str) -> TermDefinition:
    return TermDefinition(label, prefix=True)


def inflected(label: str, *suffixes: str) -> TermDefinition:
    """Match the base term and only the listed suffix forms."""

    return TermDefinition(label, suffixes=tuple(suffixes))


DEFAULT_DICTIONARY: dict[str, tuple[TermDefinition, ...]] = {
    "A_Technicko_procesne": (
        prefix("vulnerabilit"),
        exact("malware"),
        inflected("incident response", "s"),
        exact("ransomware"),
        inflected("threat actor", "s"),
        exact("resilience"),
        exact("risk management"),
        exact("cybersecurity"),
        inflected("mitigation", "s"),
        inflected("breach", "es", "ed", "ing"),
        exact("phishing"),
        exact("ddos"),
        prefix("zranitelnost"),
        prefix("zraniteľnost"),
        prefix("kybernetická bezpečnost"),
        exact("kybernetická bezpečnosť"),
        prefix("řízení rizik"),
        exact("riadenie rizík"),
        prefix("odolnost"),
        exact("odolnosť"),
        prefix("hrozb"),
        inflected("incident", "s"),
        prefix("mitigac"),
        prefix("zmírnění"),
        prefix("zmierneni"),
        prefix("schwachstell"),
        prefix("schadprogramm"),
        prefix("bedrohungsakteur"),
        prefix("resilienz"),
        prefix("risikomanagement"),
        prefix("cybersicherheit"),
        prefix("it-sicherheit"),
        prefix("vorfall"),
        prefix("vulnérabilit"),
        prefix("cybersécurité"),
        exact("gestion des risques"),
        prefix("résilience"),
        prefix("hameçonnage"),
    ),
    "B_Makroekonomicke_a_kaskadove": (
        prefix("macroeconomic"),
        exact("input-output"),
        exact("cge"),
        exact("computable general equilibrium"),
        prefix("socioeconomic"),
        prefix("cascading"),
        inflected("systemic risk", "s"),
        exact("gdp"),
        inflected("economic impact", "s"),
        inflected("supply chain", "s"),
        inflected("spillover", "s"),
        prefix("makroekonomick"),
        prefix("socioekonomick"),
        prefix("společensko-ekonomick"),
        prefix("spoločensko-ekonomick"),
        prefix("vstupno-výstup"),
        prefix("vstupy-výstupy"),
        prefix("kaskádov"),
        prefix("systémové rizik"),
        exact("hdp"),
        prefix("ekonomick"),
        prefix("hospodářsk"),
        prefix("hospodársk"),
        prefix("dodavatelsk"),
        prefix("dodávateľsk"),
        prefix("makroökonomisch"),
        prefix("sozioökonomisch"),
        prefix("systemisches risik"),
        exact("bip"),
        prefix("wirtschaftliche auswirkung"),
        prefix("lieferkette"),
        prefix("kaskaden"),
        prefix("macroéconomique"),
        prefix("socioéconomique"),
        prefix("risque systémique"),
        exact("pib"),
        prefix("impact économique"),
        prefix("chaîne d'approvisionnement"),
    ),
}


# Display concepts intentionally aggregate language variants from the dictionary.
CONCEPT_TERMS: dict[str, tuple[str, ...]] = {
    "Incident": ("incident",),
    "Kybernetická bezpečnosť": (
        "cybersecurity",
        "kybernetická bezpečnost",
        "kybernetická bezpečnosť",
        "cybersicherheit",
        "it-sicherheit",
        "cybersécurité",
    ),
    "Odolnosť": ("resilience", "odolnost", "odolnosť", "resilienz", "résilience"),
    "Zraniteľnosť": (
        "vulnerabilit",
        "zranitelnost",
        "zraniteľnost",
        "schwachstell",
        "vulnérabilit",
    ),
    "Narušenie": ("breach", "vorfall"),
    "Dodávateľský reťazec": (
        "supply chain",
        "dodavatelsk",
        "dodávateľsk",
        "lieferkette",
        "chaîne d'approvisionnement",
    ),
    "Ransomware": ("ransomware",),
    "Riadenie rizík": (
        "risk management",
        "řízení rizik",
        "riadenie rizík",
        "risikomanagement",
        "gestion des risques",
    ),
    "Phishing": ("phishing", "hameçonnage"),
    "Malware": ("malware", "schadprogramm"),
    "Zmierňovanie / mitigácia": ("mitigation", "mitigac", "zmírnění", "zmierneni"),
    "HDP": ("gdp", "hdp", "bip", "pib"),
    "DDoS": ("ddos",),
    "Reakcia na incidenty": ("incident response",),
    "Aktér hrozby": ("threat actor", "hrozb", "bedrohungsakteur"),
    "Ekonomický dopad": (
        "economic impact",
        "ekonomick",
        "hospodářsk",
        "hospodársk",
        "wirtschaftliche auswirkung",
        "impact économique",
    ),
    "Makroekonomický": ("macroeconomic", "makroekonomick", "makroökonomisch", "macroéconomique"),
    "Kaskádové javy": ("cascading", "kaskádov", "kaskaden"),
    "Socioekonomický": (
        "socioeconomic",
        "socioekonomick",
        "společensko-ekonomick",
        "spoločensko-ekonomick",
        "sozioökonomisch",
        "socioéconomique",
    ),
    "Systémové riziká": (
        "systemic risk",
        "systémové rizik",
        "systemisches risik",
        "risque systémique",
    ),
    "CGE modely rovnováhy": ("cge",),
    "Prelievanie": ("spillover",),
    "Vstup-výstup": ("input-output", "vstupno-výstup", "vstupy-výstupy"),
    "Vypočítateľná všeobecná rovnováha": ("computable general equilibrium",),
}


def validate_dictionary(dictionary: TermDictionary) -> None:
    """Fail fast on configuration mistakes that would corrupt counts."""

    if not dictionary:
        raise ValueError("The dictionary must contain at least one category")

    for category, definitions in dictionary.items():
        if not category.strip():
            raise ValueError("Category names cannot be blank")
        if not definitions:
            raise ValueError(f"Category {category!r} does not contain any terms")

        normalized = [definition.label.casefold().strip() for definition in definitions]
        duplicates = sorted({label for label in normalized if normalized.count(label) > 1})
        if duplicates:
            joined = ", ".join(duplicates)
            raise ValueError(f"Category {category!r} contains duplicate terms: {joined}")
