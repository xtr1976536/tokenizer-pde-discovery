"""Seven equation representations with a common coefficient-free interchange format."""
import json
import string

from tokenizers import Tokenizer, models, trainers
from math_tokenizer.atoms_v4 import GrammarBPE
from math_tokenizer.bpe import MathBPE
from math_tokenizer.frontend_v6 import structure_native
from math_tokenizer.eqgpt.compact_alphabet import CompactAlphabet, derive_alphabet, train_compact
from math_tokenizer.eqgpt.latex_codec import ATOM_TREES, LatexParser, latex_to_structure, render, structure_to_latex

PAD, EOS, BOS = 0, 1, 2
NAMES = ('char', 'bpe', 'unigram', 'wordpiece', 'ast-bpe', 'prefix', 'gre')
ARITY = {
    'add': 2, 'mul': 2, 'div': 2, 'neg': 1,
    **{f'v:{v}': 0 for v in 'uxt'},
    **{f'n:{n}': 0 for n in range(10)},
    **{f'pow:{n}': 1 for n in range(-8, 9)},
    **{f'fn:{f}': 1 for f in ('exp', 'sin', 'sinh', 'sqrt')},
    **{f'd:{"x" * x}{"t" * t}': 1 for x in range(7) for t in range(5) if x + t},
}


def prefix_tokens(tree):
    kind, *args = tree
    if kind in ('v', 'n'):
        return [f'{kind}:{args[0]}']
    if kind == 'fn':
        return [f'fn:{args[0]}', *prefix_tokens(args[1])]
    if kind == 'lap':
        raise ValueError('Multidimensional Laplacian')
    if kind in ('pow', 'd'):
        value = ''.join(sorted(args[1], reverse=True)) if kind == 'd' else args[1]
        return [f'{kind}:{value}', *prefix_tokens(args[0])]
    if kind in ('add', 'mul') and len(args) > 2:
        args = [args[0], (kind, *args[1:])]
    return [kind, *(token for child in args for token in prefix_tokens(child))]


def prefix_tree(tokens):
    pending = []
    for token in reversed(tokens):
        arity = ARITY[token]
        if len(pending) < arity:
            raise ValueError('Incomplete prefix expression')
        args = [pending.pop() for _ in range(arity)]
        kind, _, value = token.partition(':')
        if value:
            args.append(int(value) if kind in ('pow', 'n') else value)
        if kind == 'fn':
            args.reverse()
        pending.append((kind, *args))
    if len(pending) != 1:
        raise ValueError('Expected one prefix expression')
    return pending[0]


class Codec:
    def __init__(self, name, vocab, encode_content, decode_content):
        self.name = name
        self.vocab = vocab
        self.encode_content = encode_content
        self.decode_content = decode_content

    @property
    def size(self):
        return len(self.vocab) + 3

    def encode(self, gre):
        text = structure_to_latex(gre)
        values = self.encode_content(gre if self.name == 'gre' else text)
        return [BOS, *(value + 3 for value in values), EOS]

    def decode(self, ids):
        if len(ids) < 3 or ids[0] != BOS or ids[-1] != EOS:
            raise ValueError('Incomplete sequence')
        if any(i < 3 or i >= self.size for i in ids[1:-1]):
            raise ValueError('Invalid content ID')
        value = self.decode_content([i - 3 for i in ids[1:-1]])
        if self.name == 'gre':
            gre = value
        else:
            if not value.endswith('=0'):
                raise ValueError('Expected zero right-hand side')
            gre = latex_to_structure(value)
        validate_gre(gre)
        return gre


def validate_gre(gre):
    # GRE expresses a sum of products with optional divisors.
    body = gre[1:-1]
    if not body or len(body) % 2 != 1 or any(i not in (2, 3, 4) for i in body[1::2]):
        raise ValueError('Invalid GRE structure')
    for atom in body[::2]:
        if any(token not in ARITY for token in prefix_tokens(ATOM_TREES[atom])):
            raise ValueError('Atom outside the common one-dimensional evaluator')


def table_codec(name, alphabet, read, write):
    lookup = {token: i for i, token in enumerate(alphabet)}
    return Codec(name, alphabet, lambda obj: [lookup[token] for token in read(obj)],
                 lambda seq: write([alphabet[i] for i in seq]))


def build_codecs(texts, capacity, out):
    alphabet = derive_alphabet(texts)
    chars = [chr(x) for x in alphabet]
    if any(x not in string.printable for x in chars):
        raise ValueError('Expected the ASCII GRE LaTeX renderer')
    byte_capacity = capacity - 3 + 256 - len(alphabet)
    unconstrained = GrammarBPE(False).train(
        texts, byte_capacity, atom_budget=0, subtree_budget=0, structure_fn=structure_native)
    bpe = MathBPE()
    bpe.vocab, bpe.merges = unconstrained.vocab, unconstrained.merges
    bpe.capacity, bpe.seed = unconstrained.capacity, unconstrained.seed
    bpe.train_seconds = unconstrained.train_seconds
    ast = train_compact('ast_bpe', texts, capacity, alphabet)
    ast.save(out / 'ast-bpe.json')
    codecs = {
        'char': table_codec('char', chars, list, ''.join),
        'bpe': compact_codec('bpe', CompactAlphabet('bpe', alphabet, bpe)),
        'ast-bpe': compact_codec('ast-bpe', ast),
        'prefix': table_codec('prefix', list(ARITY), lambda text: prefix_tokens(LatexParser(text).parse()),
                              lambda seq: render(prefix_tree(seq)) + '=0'),
        # The official GRE content units are retained, with common control IDs.
        'gre': table_codec('gre', [2, 3, 4, *ATOM_TREES], lambda gre: gre[1:-1],
                           lambda seq: [5, *seq, 1]),
    }
    bpe.save(out / 'bpe.json')
    for name in ('unigram', 'wordpiece'):
        is_unigram = name == 'unigram'
        model = Tokenizer(models.Unigram() if is_unigram else models.WordPiece(max_input_chars_per_word=4096))
        trainer_class = trainers.UnigramTrainer if is_unigram else trainers.WordPieceTrainer
        settings = {'unk_token': '[UNK]'} if is_unigram else {}
        model.train_from_iterator(texts, trainer_class(
            vocab_size=capacity - 2, initial_alphabet=chars, special_tokens=['[UNK]'], **settings))
        model.save(str(out / f'{name}.json'))
        vocab = [model.id_to_token(i) for i in range(model.get_vocab_size())]
        unknown = vocab.index('[UNK]')
        keep = [i for i in range(len(vocab)) if i != unknown]
        codec = table_codec(name, keep, lambda text, model=model: model.encode(text).ids,
                            lambda ids, vocab=vocab: ''.join(vocab[i].removeprefix('##') for i in ids))
        codec.vocab = [vocab[i] for i in keep]
        codecs[name] = codec
    sizes = {name: codecs[name].size for name in ('bpe', 'ast-bpe', 'unigram', 'wordpiece')}
    if set(sizes.values()) != {capacity}:
        raise ValueError(f'Learned vocabulary capacities differ from requested {capacity}: {sizes}')
    (out / 'vocabularies.json').write_text(json.dumps({n: c.vocab for n, c in codecs.items()}, indent=2))
    return codecs


def compact_codec(name, backend):
    return Codec(name, [piece.decode() for piece in backend.vocab],
                 backend.encode, backend.decode)
