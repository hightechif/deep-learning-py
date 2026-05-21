import unittest
from numpy_impl import CharTokenizer

class TestTokenizer(unittest.TestCase):
    def test_char_tokenizer(self) -> None:
        corpus = "hello world! this is a deep learning curriculum."
        tokenizer = CharTokenizer(corpus)
        
        test_str = "hello deep learning"
        encoded = tokenizer.encode(test_str)
        decoded = tokenizer.decode(encoded)
        
        self.assertEqual(test_str, decoded)
        self.assertEqual(len(encoded), len(test_str))

if __name__ == "__main__":
    unittest.main()
