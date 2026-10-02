import torch

from signlang.continuous import collapse_glosses, glosses_to_text
from signlang.labels import ASL_ALPHABET
from signlang.temporal import build_temporal_model


def test_alphabet_has_26_classes():
    assert len(ASL_ALPHABET) == 26 and ASL_ALPHABET[0] == 'A' and ASL_ALPHABET[-1] == 'Z'


def test_temporal_transformer_forward():
    model = build_temporal_model(4, frames=4, architecture='transformer')
    output = model(torch.randn(2, 4, 3, 224, 224))
    assert output.shape == (2, 4)


def test_continuous_decoder_collapses_overlaps():
    result = collapse_glosses([{'label': 'hello', 'confidence': .9}, {'label': 'hello', 'confidence': .8}, {'label': 'world', 'confidence': .9}])
    assert glosses_to_text(result) == 'hello world'
