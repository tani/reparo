from reparo.config import load_languages, resolve


def test_full_profile_contains_every_flores_200_language_configuration():
    manifest = load_languages()
    full = resolve("full", compile_enabled=False)
    assert len(manifest) == 204
    assert len(full.languages) == 204
    assert [language["flores_code"] for language in full.languages] == [
        language["flores_code"] for language in manifest
    ]
