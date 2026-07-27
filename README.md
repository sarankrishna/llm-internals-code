# LLM Internals — Code Examples

Companion code repository for *Understanding Internals of Large Language Models: An Engineer's
Handbook* by Saravanan Krishnaswamy.

Each file here is referenced by name from a chapter's **Code** section in the book. They're kept
small, self-contained, and runnable with no external dependencies beyond the Python standard
library unless a chapter says otherwise.

## Structure

Files are organized by part and chapter, mirroring the book's own structure:

```
examples/
└── part-1-foundations/
    ├── model_memory_footprint.py   (Chapter 1 — Introduction to LLMs)
    ├── word_vector_arithmetic.py   (Chapter 2 — History of NLP)
    └── compute_optimal_scaling.py  (Chapter 3 — Foundation Models)
```

## Running an example

Each file's own docstring documents its usage, e.g.:

```
python examples/part-1-foundations/model_memory_footprint.py --params 32
```

## License

MIT — see `LICENSE`. Unlike the book itself, this code is free to copy, adapt, and reuse.
