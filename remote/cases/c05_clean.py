from dataclasses import dataclass


@dataclass(frozen=True)
class Money:
    cents: int
    currency: str

    def add(self, other: "Money") -> "Money":
        if other.currency != self.currency:
            raise ValueError("currency mismatch")
        return Money(self.cents + other.cents, self.currency)


def total(values: list[Money], currency: str) -> Money:
    acc = Money(0, currency)
    for v in values:
        acc = acc.add(v)
    return acc
