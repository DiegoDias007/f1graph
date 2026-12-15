from f1graph.graph.resolver import EntityRecord, EntityResolver


def _sample_resolver() -> EntityResolver:
    return EntityResolver(
        [
            EntityRecord("Piloto", "ayrton-senna", "Ayrton Senna", ("Ayrton Senna da Silva",)),
            EntityRecord("Piloto", "bruno-senna", "Bruno Senna"),
            EntityRecord("Piloto", "max-verstappen", "Max Verstappen"),
            EntityRecord("Piloto", "jos-verstappen", "Jos Verstappen"),
            EntityRecord("Equipe", "red-bull", "Red Bull", ("Red Bull Racing",)),
            EntityRecord("Equipe", "ferrari", "Ferrari", ("Scuderia Ferrari",)),
            EntityRecord("Circuito", "monaco", "Monaco", ("Circuit de Monaco", "Monte Carlo")),
            EntityRecord("Circuito", "interlagos", "Interlagos", ("Sao Paulo", "Brazil")),
            EntityRecord("Motor", "honda", "Honda"),
            EntityRecord("GrandePremio", "brazil", "Brazil", ("Brazilian Grand Prix",)),
            EntityRecord(
                "GrandePremio",
                "70th-anniversary",
                "70th Anniversary",
                ("70th Anniversary Grand Prix",),
            ),
        ]
    )


def test_exact_match_beats_alias() -> None:
    resolver = _sample_resolver()
    assert resolver.resolve("Jos Verstappen", label="Piloto").entity.id == "jos-verstappen"
    assert resolver.resolve("Bruno Senna", label="Piloto").entity.id == "bruno-senna"


def test_ptbr_aliases_and_shorthand() -> None:
    resolver = _sample_resolver()
    assert resolver.resolve("Verstappen", label="Piloto").entity.id == "max-verstappen"
    assert resolver.resolve("Mônaco", label="Circuito").entity.id == "monaco"
    assert resolver.resolve("São Paulo", label="Circuito").entity.id == "interlagos"
    assert resolver.resolve("RBR", label="Equipe").entity.id == "red-bull"
    assert resolver.resolve("GP do Brasil", label="GrandePremio").entity.id == "brazil"
    assert (
        resolver.resolve("70th Anniversary", label="GrandePremio").entity.id == "70th-anniversary"
    )


def test_fuzzy_typo_and_unknown_suggestions() -> None:
    resolver = _sample_resolver()
    assert resolver.resolve("Ayrton Sena", label="Piloto").entity.id == "ayrton-senna"

    miss = resolver.resolve("Piloto Inexistente XYZ", label="Piloto")
    assert miss.entity is None
    assert len(miss.suggestions) > 0


def test_canonical_name_beats_earlier_record_alias_and_2026_aliases() -> None:
    resolver = EntityResolver(
        [
            EntityRecord("Equipe", "rb", "RB", ("Racing Bulls",)),
            EntityRecord("Equipe", "racing-bulls", "Racing Bulls", ("Visa Cash App Racing Bulls",)),
            EntityRecord("Circuito", "madring", "Madring", ("Madrid",)),
            EntityRecord("GrandePremio", "barcelona-catalunya", "Barcelona-Catalunya"),
            EntityRecord("Piloto", "kimi-antonelli", "Kimi Antonelli"),
            EntityRecord("Piloto", "isack-hadjar", "Isack Hadjar"),
        ]
    )
    assert resolver.resolve("Racing Bulls", label="Equipe").entity.id == "racing-bulls"
    assert resolver.resolve("VCARB", label="Equipe").entity.id == "racing-bulls"
    assert resolver.resolve("Madri", label="Circuito").entity.id == "madring"
    assert (
        resolver.resolve("GP de Barcelona", label="GrandePremio").entity.id
        == "barcelona-catalunya"
    )
    assert resolver.resolve("Antonelli", label="Piloto").entity.id == "kimi-antonelli"
    assert resolver.resolve("Hadjar", label="Piloto").entity.id == "isack-hadjar"
