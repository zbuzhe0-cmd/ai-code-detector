import ast
import io
import keyword
import re
import tokenize
from collections import Counter
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


FEATURE_NAMES = [
    "lines", "mean_line_length", "blank_ratio", "comment_ratio",
    "docstring", "type_hint_count", "mean_identifier_length",
    "unique_token_ratio", "ast_nodes", "ast_depth", "functions",
    "returns", "ifs", "loops", "calls", "complexity_proxy",
]


def _depth(node):
    children = list(ast.iter_child_nodes(node))
    return 1 if not children else 1 + max(_depth(x) for x in children)


def code_features(code: str):
    lines = code.splitlines() or [""]
    nonempty = [x for x in lines if x.strip()]
    comments = [x for x in lines if x.lstrip().startswith("#")]
    identifiers, tokens = [], []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.NAME:
                tokens.append(tok.string)
                if not keyword.iskeyword(tok.string):
                    identifiers.append(tok.string)
            elif tok.type in (tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                tokens.append(tok.string)
    except (tokenize.TokenError, IndentationError):
        pass

    counts = Counter()
    depth = nodes = docstring = hints = 0
    try:
        tree = ast.parse(code)
        nodes = sum(1 for _ in ast.walk(tree))
        depth = _depth(tree)
        docstring = int(ast.get_docstring(tree) is not None or any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(n)
            for n in ast.walk(tree)
        ))
        for n in ast.walk(tree):
            counts[type(n).__name__] += 1
            if isinstance(n, ast.arg) and n.annotation is not None:
                hints += 1
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns is not None:
                hints += 1
    except SyntaxError:
        pass

    values = [
        len(lines),
        sum(map(len, nonempty)) / max(1, len(nonempty)),
        (len(lines) - len(nonempty)) / max(1, len(lines)),
        len(comments) / max(1, len(lines)),
        docstring,
        hints,
        sum(map(len, identifiers)) / max(1, len(identifiers)),
        len(set(tokens)) / max(1, len(tokens)),
        nodes,
        depth,
        counts["FunctionDef"] + counts["AsyncFunctionDef"],
        counts["Return"],
        counts["If"],
        counts["For"] + counts["While"],
        counts["Call"],
        1 + counts["If"] + counts["For"] + counts["While"] + counts["ExceptHandler"] + counts["BoolOp"],
    ]
    return values


def normalize_code(code: str):
    return re.sub(r"\s+", " ", code).strip()


class StyleTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return np.asarray([code_features(x) for x in X], dtype=float)


class TextTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return [normalize_code(x) for x in X]

