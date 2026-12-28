from .Autoformer import Model as Autoformer
from .FEDformer import Model as FEDformer
from .iTransformer import Model as iTransformer
from .Transformer import Model as Transformer

MODEL_MAP = {
    'FEDformer': FEDformer,
    'Autoformer': Autoformer,
    'Transformer': Transformer,
    'iTransformer': iTransformer,
}
