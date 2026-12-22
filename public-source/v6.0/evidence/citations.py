"""Shared literal source-location validation."""


def quote_at(passages, index, quote):
    return (type(index) is int and 0 <= index < len(passages)
            and bool(quote.strip()) and quote in passages[index]["text"])
