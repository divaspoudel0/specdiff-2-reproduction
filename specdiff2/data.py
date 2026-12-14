FIXED_PROMPTS = [
    "Once upon a time, a little girl named Lily found a small key in the garden. She decided to",
    "Tom had three apples and bought two more bags with four apples in each bag. He now has",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "The capital of France is Paris. The capital of Japan is",
    "Maria was saving money to buy a bicycle. Every week she earned five dollars babysitting. After six weeks she had",
    "A train travels sixty miles per hour for two and a half hours. The distance traveled is",
    "def largest_number(numbers):\n    best = numbers[0]\n    for value in numbers:\n        if value > best:\n            best =",
    "When the sun rose over the village, the farmers walked to their fields and",
    "Jack planted ten tomato seeds. Eight of them grew into plants. The number that did not grow was",
    "Write a haiku about autumn leaves falling in a quiet forest:",
    "class Animal:\n    def __init__(self, name):\n        self.name = name\n    def speak(self):\n        return",
    "Sarah had twenty-four marbles. She gave a third of them to her brother. She kept",
    "The library was quiet except for the sound of pages turning as readers",
    "A rectangle has length nine cm and width four cm. Its area is",
    "for i in range(5):\n    print(i * i)\n",
    "Ben was nervous before his piano recital because he had only practiced",
    "The chef chopped the onions carefully and added them to the pan with",
    "If a book costs twelve dollars and you pay with a twenty dollar bill, your change is",
    "def reverse_string(text):\n    result = \"\"\n    for char in text:\n        result = char +",
    "Grandma told a story about a brave sailor who crossed the ocean during",
    "A baker made thirty-six muffins and packed them into boxes of six. He filled",
    "The scientist mixed the blue liquid with the clear liquid and observed that",
    "class Calculator:\n    def add(self, a, b):\n        return a + b\n    def subtract(self, a, b):\n        return a -",
    "Emma found a lost puppy behind the school and decided to",
]


def load_texts(max_rows, seed):
    from datasets import load_dataset

    last_error = None
    attempts = [
        ("roneneldan/TinyStories", None),
        ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    ]
    for name, config_name in attempts:
        try:
            if config_name is None:
                dataset = load_dataset(name, split="train", streaming=True)
            else:
                dataset = load_dataset(name, config_name, split="train", streaming=True)
            texts = []
            for row in dataset:
                text = row.get("text", "") if isinstance(row, dict) else ""
                if text and len(text.strip()) > 20:
                    texts.append(text)
                if len(texts) >= max_rows:
                    break
            if len(texts) >= 100:
                return texts, name
        except Exception as error:
            last_error = error
    raise RuntimeError(f"dataset loading failed: {last_error}")


def tokenize_texts(texts, tokenizer, seq_len):
    chunks = []
    buffer = []
    eos_id = tokenizer.eos_token_id
    for text in texts:
        ids = tokenizer.encode(text)
        buffer.extend(ids)
        buffer.append(eos_id)
        while len(buffer) >= seq_len + 1:
            chunks.append(buffer[: seq_len + 1])
            buffer = buffer[seq_len:]
    return chunks
