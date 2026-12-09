"""A recoverable violation of the station protocol."""


class Invalid(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)
