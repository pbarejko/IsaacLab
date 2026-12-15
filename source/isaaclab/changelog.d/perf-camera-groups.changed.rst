* **Breaking:** Grouped camera outputs by renderer and capture path to reduce overhead for shared batches.
  Custom renderers must retain identity-based equality and hashing. For dataclasses, use ``@dataclass(eq=False)``.
