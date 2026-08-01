"""Small record helpers used instead of annotation-heavy dataclasses."""


class SimpleRecord:
    _fields = ()
    _defaults = {}

    def __init__(self, *args, **kwargs):
        if len(args) > len(self._fields):
            raise TypeError(
                f"{type(self).__name__} expected at most {len(self._fields)} positional "
                f"arguments, got {len(args)}"
            )

        values = {}
        for field, value in zip(self._fields, args):
            values[field] = value

        for field in self._fields[len(args) :]:
            if field in kwargs:
                values[field] = kwargs.pop(field)
            elif field in self._defaults:
                values[field] = self._defaults[field]
            else:
                raise TypeError(
                    f"{type(self).__name__} missing required argument: {field}"
                )

        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"{type(self).__name__} got unexpected arguments: {names}")

        for field in self._fields:
            setattr(self, field, values[field])

    def to_dict(self):
        return {field: _as_plain_value(getattr(self, field)) for field in self._fields}

    def __repr__(self):
        pairs = ", ".join(f"{field}={getattr(self, field)!r}" for field in self._fields)
        return f"{type(self).__name__}({pairs})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()


def asdict(record):
    if isinstance(record, SimpleRecord):
        return record.to_dict()
    if hasattr(record, "_asdict"):
        return dict(record._asdict())
    if hasattr(record, "__dict__"):
        return dict(record.__dict__)
    raise TypeError(f"Cannot convert {type(record).__name__} to a dict")


def _as_plain_value(value):
    if isinstance(value, SimpleRecord):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: _as_plain_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_as_plain_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_as_plain_value(item) for item in value)
    return value
