import unittest

from app.command.recognizer import RuleBasedCommandRecognizer


class RuleBasedCommandRecognizerTest(unittest.TestCase):
    def setUp(self):
        self.recognizer = RuleBasedCommandRecognizer()

    def test_recognizes_move_verbs(self):
        for text in ["move to the kitchen", "go to the garage", "navigate to the office"]:
            self.assertTrue(self.recognizer.recognize(text), text)

    def test_recognizes_stop(self):
        self.assertTrue(self.recognizer.recognize("stop"))
        self.assertTrue(self.recognizer.recognize("halt"))

    def test_recognizes_turn_on_off(self):
        self.assertTrue(self.recognizer.recognize("turn on the light"))
        self.assertTrue(self.recognizer.recognize("turn off the fan"))
        self.assertTrue(self.recognizer.recognize("switch on the lamp"))

    def test_recognizes_set(self):
        self.assertTrue(self.recognizer.recognize("set the light to 50 percent"))

    def test_recognizes_horn_and_mute(self):
        self.assertTrue(self.recognizer.recognize("horn on"))
        self.assertTrue(self.recognizer.recognize("make some noise"))
        self.assertTrue(self.recognizer.recognize("mute"))

    def test_rejects_unsupported_chatter(self):
        for text in ["hello", "what's the weather like", "tell me a joke"]:
            self.assertFalse(self.recognizer.recognize(text), text)

    def test_rejects_empty_and_blank(self):
        self.assertFalse(self.recognizer.recognize(""))
        self.assertFalse(self.recognizer.recognize("   "))

    def test_case_insensitive(self):
        self.assertTrue(self.recognizer.recognize("MOVE to the kitchen"))
        self.assertTrue(self.recognizer.recognize("Turn On the light"))


if __name__ == "__main__":
    unittest.main()
