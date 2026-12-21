"""Проверяет отделение функциональных категорий от названий ингредиентов."""

import unittest

from ingredient_matcher import match_composition, strip_functional_category


class FunctionalCategoryTests(unittest.TestCase):
    def test_category_prefixes(self):
        for text, expected in (
            ("консервант нитрат натрия", "нитрат натрия"),
            ("Краситель: кармин", "кармин"),
            ("разрыхлители — сода", "сода"),
            ("регулятор кислотности: лимонная кислота", "лимонная кислота"),
        ):
            with self.subTest(text=text):
                self.assertEqual(strip_functional_category(text), expected)

    def test_matches_catalog_name(self):
        result = match_composition("консервант нитрат натрия", ["нитрат натрия"])
        self.assertEqual(result["ingredients"][0]["canonical_name"], "нитрат натрия")
        self.assertEqual(result["ingredients"][0]["match_score"], 1.0)
        self.assertEqual(result["ingredients"][0]["token_raw"], "консервант нитрат натрия")

    def test_category_in_brackets(self):
        result = match_composition("консервант (нитрат натрия), краситель (кармин)", ["нитрат натрия", "кармин"])
        self.assertEqual({item["canonical_name"] for item in result["ingredients"]}, {"нитрат натрия", "кармин"})
        self.assertEqual(result["unmatched_tokens"], [])

    def test_exact_catalog_name_has_priority(self):
        result = match_composition("консервант нитрат натрия", ["консервант нитрат натрия", "нитрат натрия"])
        self.assertEqual(result["ingredients"][0]["canonical_name"], "консервант нитрат натрия")

    def test_category_in_catalog(self):
        name = "консервант нитрат натрия"
        aliases = {name: {"ingredient_id": "42", "canonical_name_ru": name}}
        result = match_composition("нитрат натрия", [name], aliases)
        self.assertEqual(result["ingredients"][0]["canonical_name"], name)
        self.assertEqual(result["ingredients"][0]["ingredient_id"], "42")
        self.assertEqual(result["ingredients"][0]["match_score"], 1.0)

    def test_categories_on_both_sides(self):
        result = match_composition("консервант нитрат натрия", ["нитрат натрия"])
        self.assertEqual(result["ingredients"][0]["canonical_name"], "нитрат натрия")
        result = match_composition("нитрат натрия", ["консервант нитрат натрия"])
        self.assertEqual(result["ingredients"][0]["canonical_name"], "консервант нитрат натрия")

    def test_ambiguous_normalized_names_are_not_auto_accepted(self):
        names = ["консервант нитрат натрия", "стабилизатор нитрат натрия"]
        aliases = {name: {"ingredient_id": str(i), "canonical_name_ru": name}
                   for i, name in enumerate(names)}
        result = match_composition("нитрат натрия", names, aliases)
        self.assertEqual(result["ingredients"], [])
        self.assertEqual(result["unmatched_tokens"], ["нитрат натрия"])

    def test_category_is_not_removed_inside_word(self):
        self.assertEqual(strip_functional_category("консервантный раствор"), "консервантный раствор")
        self.assertEqual(strip_functional_category("консервант"), "консервант")


if __name__ == "__main__":
    unittest.main()
