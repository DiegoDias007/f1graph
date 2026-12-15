from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from f1graph.graph.client import MemgraphClient
from f1graph.models import EntityLabel


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(ascii_only.lower().strip().split())


@dataclass(frozen=True)
class EntityRecord:
    label: EntityLabel
    id: str
    nome: str
    aliases: tuple[str, ...] = ()


# Common PT-BR and shorthand aliases mapped to canonical F1DB ids.
CURATED_ALIASES: dict[EntityLabel, dict[str, str]] = {
    "Piloto": {
        "senna": "ayrton-senna",
        "verstappen": "max-verstappen",
        "hamilton": "lewis-hamilton",
        "schumacher": "michael-schumacher",
        "schumi": "michael-schumacher",
        "prost": "alain-prost",
        "alonso": "fernando-alonso",
        "vettel": "sebastian-vettel",
        "leclerc": "charles-leclerc",
        "norris": "lando-norris",
        "piastri": "oscar-piastri",
        "sainz": "carlos-sainz-jr",
        "piquet": "nelson-piquet",
        "fittipaldi": "emerson-fittipaldi",
        "barrichello": "rubens-barrichello",
        "rubinho": "rubens-barrichello",
        "massa": "felipe-massa",
        "raikkonen": "kimi-raikkonen",
        "rosberg": "nico-rosberg",
        "lauda": "niki-lauda",
        "fangio": "juan-manuel-fangio",
        "mansell": "nigel-mansell",
        "hakkinen": "mika-hakkinen",
        "ricciardo": "daniel-ricciardo",
        "perez": "sergio-perez",
        "checo": "sergio-perez",
        "russell": "george-russell",
        "bortoleto": "gabriel-bortoleto",
        "antonelli": "kimi-antonelli",
        "hadjar": "isack-hadjar",
        "bearman": "oliver-bearman",
        "lawson": "liam-lawson",
        "colapinto": "franco-colapinto",
        "lindblad": "arvid-lindblad",
        "hulkenberg": "nico-hulkenberg",
        "bottas": "valtteri-bottas",
        "albon": "alexander-albon",
        "gasly": "pierre-gasly",
        "ocon": "esteban-ocon",
        "stroll": "lance-stroll",
        "tsunoda": "yuki-tsunoda",
    },
    "Equipe": {
        "rbr": "red-bull",
        "red bull racing": "red-bull",
        "scuderia ferrari": "ferrari",
        "mercedes amg": "mercedes",
        "aston": "aston-martin",
        "rb": "rb",
        "racing bulls": "racing-bulls",
        "vcarb": "racing-bulls",
        "toro rosso": "toro-rosso",
        "alphatauri": "alphatauri",
        "alpha tauri": "alphatauri",
        "haas": "haas",
        "sauber": "sauber",
        "kick sauber": "kick-sauber",
    },
    "Circuito": {
        "monaco": "monaco",
        "monte carlo": "monaco",
        "interlagos": "interlagos",
        "sao paulo": "interlagos",
        "brasil": "interlagos",
        "jacarepagua": "jacarepagua",
        "spa": "spa-francorchamps",
        "belgica": "spa-francorchamps",
        "silverstone": "silverstone",
        "inglaterra": "silverstone",
        "gra bretanha": "silverstone",
        "monza": "monza",
        "italia": "monza",
        "suzuka": "suzuka",
        "japao": "suzuka",
        "imola": "imola",
        "canada": "montreal",
        "montreal": "montreal",
        "austria": "spielberg",
        "red bull ring": "spielberg",
        "hungria": "hungaroring",
        "bahrein": "bahrain",
        "singapura": "marina-bay",
        "arabia saudita": "jeddah",
        "jeddah": "jeddah",
        "baku": "baku",
        "azerbaijao": "baku",
        "abu dhabi": "yas-marina",
        "yas marina": "yas-marina",
        "las vegas": "las-vegas",
        "miami": "miami",
        "austin": "austin",
        "cota": "austin",
        "mexico": "mexico-city",
        "espanha": "catalunya",
        "barcelona": "catalunya",
        "australia": "melbourne",
        "melbourne": "melbourne",
        "holanda": "zandvoort",
        "zandvoort": "zandvoort",
        "china": "shanghai",
        "xangai": "shanghai",
        "catar": "lusail",
        "qatar": "lusail",
        "madri": "madring",
        "madrid": "madring",
        "madring": "madring",
    },
    "Motor": {
        "rbpt": "honda-rbpt",
        "red bull powertrains": "red-bull-powertrains",
        "tag": "tag-porsche",
    },
    "GrandePremio": {
        "gp do brasil": "brazil",
        "gp de sao paulo": "sao-paulo",
        "gp de monaco": "monaco",
        "gp da belgica": "belgium",
        "gp da italia": "italy",
        "gp da gra bretanha": "great-britain",
        "gp da inglaterra": "great-britain",
        "gp da australia": "australia",
        "gp do 70 aniversario": "70th-anniversary",
        "70th anniversary": "70th-anniversary",
        "gp de sakhir": "sakhir",
        "sakhir": "sakhir",
        "gp da estiria": "styria",
        "estiria": "styria",
        "gp da emilia romagna": "emilia-romagna",
        "emilia romagna": "emilia-romagna",
        "gp de san marino": "san-marino",
        "gp do bahrein": "bahrain",
        "gp da austria": "austria",
        "gp da espanha": "spain",
        "gp do japao": "japan",
        "gp da franca": "france",
        "gp da alemanha": "germany",
        "gp dos estados unidos": "united-states",
        "gp do canada": "canada",
        "gp do mexico": "mexico",
        "gp da cidade do mexico": "mexico-city",
        "gp da hungria": "hungary",
        "gp de abu dhabi": "abu-dhabi",
        "gp de singapura": "singapore",
        "gp da china": "china",
        "gp da holanda": "netherlands",
        "gp dos paises baixos": "netherlands",
        "gp do catar": "qatar",
        "gp do qatar": "qatar",
        "gp da arabia saudita": "saudi-arabia",
        "gp de miami": "miami",
        "gp de las vegas": "las-vegas",
        "gp do azerbaijao": "azerbaijan",
        "gp de barcelona": "barcelona-catalunya",
        "gp de barcelona catalunya": "barcelona-catalunya",
    },
}


@dataclass(frozen=True)
class ResolutionResult:
    entity: EntityRecord | None
    suggestions: tuple[str, ...] = ()


class EntityResolver:
    """Fuzzy and alias-aware entity resolver backed by an in-memory catalog."""

    def __init__(self, records: list[EntityRecord]) -> None:
        self._records = records
        self._by_label: dict[EntityLabel, list[EntityRecord]] = {
            "Piloto": [],
            "Equipe": [],
            "Circuito": [],
            "Motor": [],
            "GrandePremio": [],
        }
        self._by_label_id: dict[tuple[EntityLabel, str], EntityRecord] = {}
        self._exact_lookup: dict[tuple[EntityLabel, str], EntityRecord] = {}

        for rec in records:
            self._by_label[rec.label].append(rec)
            self._by_label_id[(rec.label, rec.id)] = rec
            for candidate in (rec.id, rec.nome):
                key = normalize_text(candidate)
                if key:
                    self._exact_lookup.setdefault((rec.label, key), rec)

        for rec in records:
            for alias in rec.aliases:
                key = normalize_text(alias)
                if key:
                    self._exact_lookup.setdefault((rec.label, key), rec)

    @classmethod
    def from_memgraph(cls, client: MemgraphClient) -> EntityResolver:
        records: list[EntityRecord] = []
        queries: list[tuple[EntityLabel, str]] = [
            (
                "Piloto",
                "MATCH (n:Piloto) RETURN n.id AS id, n.nome AS nome, n.nome_completo AS extra",
            ),
            (
                "Equipe",
                "MATCH (n:Equipe) RETURN n.id AS id, n.nome AS nome, n.nome_completo AS extra",
            ),
            (
                "Circuito",
                "MATCH (n:Circuito) "
                "RETURN n.id AS id, n.nome AS nome, n.nome_completo AS extra, "
                "n.cidade AS cidade, n.pais AS pais",
            ),
            ("Motor", "MATCH (n:Motor) RETURN n.id AS id, n.nome AS nome"),
            (
                "GrandePremio",
                "MATCH (n:GrandePremio) "
                "RETURN n.id AS id, n.nome AS nome, n.nome_completo AS extra, n.pais AS pais",
            ),
        ]
        for label, cypher in queries:
            for row in client.query(cypher):
                aliases = tuple(
                    str(row[k])
                    for k in ("extra", "cidade", "pais")
                    if row.get(k) and str(row[k]) != str(row["nome"])
                )
                records.append(
                    EntityRecord(
                        label=label,
                        id=str(row["id"]),
                        nome=str(row["nome"]),
                        aliases=aliases,
                    )
                )
        return cls(records)

    def resolve(
        self,
        query: str,
        label: EntityLabel | None = None,
        min_score: float = 78.0,
    ) -> ResolutionResult:
        norm = normalize_text(query)
        if not norm:
            return ResolutionResult(entity=None)

        labels: list[EntityLabel] = (
            [label] if label else ["Piloto", "Equipe", "Circuito", "Motor", "GrandePremio"]
        )

        # 1. Exact name / id match always wins over aliases.
        for lbl in labels:
            exact = self._exact_lookup.get((lbl, norm))
            if exact is not None:
                return ResolutionResult(entity=exact)

        # 2. Curated PT-BR / shorthand aliases.
        for lbl in labels:
            alias_id = CURATED_ALIASES.get(lbl, {}).get(norm)
            if alias_id and (lbl, alias_id) in self._by_label_id:
                return ResolutionResult(entity=self._by_label_id[(lbl, alias_id)])

        # 3. Fuzzy match over names and aliases.
        choices: list[tuple[str, EntityRecord]] = []
        for lbl in labels:
            for rec in self._by_label[lbl]:
                choices.append((normalize_text(rec.nome), rec))
                for alias in rec.aliases:
                    choices.append((normalize_text(alias), rec))

        if not choices:
            return ResolutionResult(entity=None)

        choice_strings = [c[0] for c in choices]
        matches = process.extract(norm, choice_strings, scorer=fuzz.WRatio, limit=6)

        best_rec: EntityRecord | None = None
        best_score = 0.0
        suggestions: list[str] = []
        seen_ids: set[tuple[EntityLabel, str]] = set()

        for _, score, idx in matches:
            rec = choices[idx][1]
            key = (rec.label, rec.id)
            if key in seen_ids:
                continue
            seen_ids.add(key)
            if best_rec is None:
                best_rec = rec
                best_score = float(score)
            suggestions.append(f"{rec.nome} ({rec.label})")
            if len(suggestions) >= 3:
                break

        if best_rec is not None and best_score >= min_score:
            return ResolutionResult(entity=best_rec, suggestions=tuple(suggestions))

        return ResolutionResult(entity=None, suggestions=tuple(suggestions))
