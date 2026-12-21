"""Проверяет выделение блоков на текстах с характерными ошибками этикеток."""

import unittest

from ingredient_matcher import split_top_level
from label_boundaries import extract_allergens_block, extract_composition_block


class LabelBoundariesTests(unittest.TestCase):
    def test_nested_brackets_preserve_ingredients(self):
        text = "Состав: соус (вода, смесь (мука, соль)), сахар. Пищевая ценность: 100"
        composition = extract_composition_block(text)
        self.assertEqual(composition, "соус (вода, смесь (мука, соль)), сахар")
        self.assertEqual(split_top_level(composition), ["соус (вода, смесь (мука, соль))", "сахар"])

    def test_warning_inside_brackets(self):
        text = "Состав: соус (вода, пшеница (содержит глютен)), соль. Изготовитель: завод"
        self.assertEqual(extract_composition_block(text), "соус (вода, пшеница (содержит глютен)), соль")
        self.assertEqual(extract_allergens_block(text), "глютен")

    def test_multilingual_ocr_heading_and_end(self):
        text = "Cостав: мука, сахар. Пищевая и энергетическая ценность: 100"
        self.assertEqual(extract_composition_block(text), "мука, сахар")

    def test_allergen_warning_and_storage(self):
        text = "Ингредиенты: мука, вода. Может содержать следы орехов. Условия хранения: сухое место"
        self.assertEqual(extract_composition_block(text), "мука, вода")
        self.assertEqual(extract_allergens_block(text), "орехов")

    def test_unclosed_bracket_before_next_line(self):
        text = "Состав: мука (пшеница, соль\nСрок годности: 12 месяцев"
        self.assertEqual(extract_composition_block(text), "мука (пшеница, соль")


if __name__ == "__main__":
    unittest.main()
