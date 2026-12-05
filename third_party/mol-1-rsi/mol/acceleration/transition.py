from types import MethodType
import sys
import torch
from mol.acceleration import UPSTREAM

def install_transitions(model, stats):
    root = str(UPSTREAM / 'common/opt_core')
    if root not in sys.path:
        sys.path.insert(0, root)
    from opt_core.kernels import transition as provider
    from mol.model.modules.primitives import Transition
    for module in model.modules():
        if not isinstance(module, Transition):
            continue
        original = module._eval_chunk

        def evaluate(self, x, original=original):
            if self.training or torch.is_grad_enabled() or (not x.is_cuda) or (x.dtype != torch.bfloat16):
                stats['transition_fallback_precision_or_grad'] += 1
                return original(x)
            parameters = tuple(self.parameters())
            signature = tuple(((p.data_ptr(), p._version, p.dtype, p.device) for p in parameters))
            if getattr(self, '_mol_pack_signature', None) != signature:
                self._mol_transition_pack = provider.pack(w_o=self.linear_no_bias.weight, w_a=self.linear_no_bias_a.weight, w_b=self.linear_no_bias_b.weight, ln_w=self.layernorm1.weight, ln_b=self.layernorm1.bias, eps=self.layernorm1.eps)
                self._mol_pack_signature = signature
            try:
                word = 'v2@bm16bh32w4s1il0' if self.c_in in (192, 320, 448) else 'fast'
                (out, selected) = provider.transition(x, self._mol_transition_pack, word=word, residual=False, n_tokens=x.shape[-2], family='pair')
            except provider.Refusal as exc:
                stats[f'transition_refused_c{self.c_in}:{exc.kind}'] += 1
                return original(x)
            stats[f'transition_served_c{self.c_in}'] += 1
            return out
        module._eval_chunk = MethodType(evaluate, module)
